import argparse
import json
import os
from collections import defaultdict

import torch

from datasets import build_dataset, collate_fn
from engines.defaults import default_config_parser
from models import build_model


def move_to_device(input_dict, device):
    for key, value in input_dict.items():
        if isinstance(value, torch.Tensor):
            input_dict[key] = value.to(device, non_blocking=device.type == "cuda")
    return input_dict


def compute_feature_anisotropy(feat, batch, max_points=2048, power_iters=2):
    num_clouds = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    ratios = []
    for cloud_idx in range(num_clouds):
        cloud_feat = feat[batch == cloud_idx].float()
        if cloud_feat.shape[0] == 0:
            continue

        if cloud_feat.shape[0] > max_points:
            indices = torch.linspace(
                0,
                cloud_feat.shape[0] - 1,
                steps=max_points,
                device=cloud_feat.device,
            ).long()
            cloud_feat = cloud_feat.index_select(0, indices)

        cloud_feat = cloud_feat - cloud_feat.mean(dim=0, keepdim=True)
        cloud_energy = cloud_feat.pow(2).mean(dim=0)
        if cloud_energy.sum() < 1e-6:
            ratios.append(0.0)
            continue

        direction = torch.nn.functional.normalize(cloud_energy, dim=0)
        for _ in range(power_iters):
            direction = cloud_feat.t().matmul(cloud_feat.matmul(direction))
            direction = torch.nn.functional.normalize(direction, dim=0)

        projected = cloud_feat.matmul(direction)
        principal_var = projected.pow(2).mean()
        total_var = cloud_feat.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
        ratio = (principal_var / total_var).clamp(0.0, 1.0).item()
        ratios.append(ratio)

    if not ratios:
        return 0.0
    return float(sum(ratios) / len(ratios))


def analyze_stage_anisotropy(model, data_loader, num_batches=20, output_path="tamdr_stage_anisotropy.png"):
    import matplotlib.pyplot as plt

    backbone = getattr(model, "backbone", model)
    backbone = getattr(backbone, "module", backbone)
    assert hasattr(backbone, "enc"), "analyze_stage_anisotropy expects a LitePT-like backbone."

    device = next(model.parameters()).device
    stage_metrics = defaultdict(list)
    handles = []

    for stage_name, stage_module in backbone.enc._modules.items():
        def stage_hook(module, inputs, output, name=stage_name):
            if hasattr(output, "feat") and hasattr(output, "batch"):
                ratio = compute_feature_anisotropy(
                    output.feat.detach(),
                    output.batch.detach(),
                )
                stage_metrics[name].append(ratio)

        handles.append(stage_module.register_forward_hook(stage_hook))

    model.eval()
    with torch.no_grad():
        for batch_idx, input_dict in enumerate(data_loader):
            if batch_idx >= num_batches:
                break
            input_dict = move_to_device(input_dict, device)
            model(input_dict)

    for handle in handles:
        handle.remove()

    stage_names = list(backbone.enc._modules.keys())
    mean_ratios = [
        float(sum(stage_metrics[name]) / max(len(stage_metrics[name]), 1))
        for name in stage_names
    ]

    transition_stage = None
    for idx in range(1, len(backbone.enc_attn)):
        if backbone.enc_attn[idx] and not backbone.enc_attn[idx - 1]:
            transition_stage = idx
            break

    fig, ax = plt.subplots(figsize=(8, 4.5))
    stage_indices = list(range(len(stage_names)))
    colors = ["#375E97" if not backbone.enc_attn[idx] else "#FB6542" for idx in stage_indices]

    ax.plot(stage_indices, mean_ratios, color="#1f1f1f", linewidth=2.0, zorder=1)
    ax.scatter(stage_indices, mean_ratios, c=colors, s=80, zorder=2)

    if transition_stage is not None and transition_stage < len(stage_indices):
        ax.axvline(
            transition_stage,
            color="#3F681C",
            linestyle="--",
            linewidth=1.5,
            label="conv->attn transition",
        )

    ax.set_xticks(stage_indices)
    ax.set_xticklabels(stage_names)
    ax.set_ylabel("Feature Anisotropy Ratio")
    ax.set_xlabel("Encoder Stage")
    ax.set_title("Stage-wise Feature Anisotropy in LitePT")
    ax.grid(alpha=0.25, linestyle=":")
    if transition_stage is not None:
        ax.legend(frameon=False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    summary_path = os.path.splitext(output_path)[0] + ".json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stages": stage_names,
                "anisotropy_ratio": mean_ratios,
                "transition_stage": transition_stage,
            },
            f,
            indent=2,
        )

    return dict(
        stages=stage_names,
        anisotropy_ratio=mean_ratios,
        transition_stage=transition_stage,
        figure_path=output_path,
        summary_path=summary_path,
    )


def build_loader_from_cfg(cfg, split="val", batch_size=1, num_workers=2):
    dataset_cfg = getattr(cfg.data, split)
    dataset = build_dataset(dataset_cfg)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_fn,
    )


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    return missing, unexpected


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze LitePT stage anisotropy.")
    parser.add_argument("--config-file", required=True, help="Path to config file.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--num-batches", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--output",
        default="analysis/tamdr_stage_anisotropy.png",
        help="Output figure path.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = default_config_parser(args.config_file, options=None)
    model = build_model(cfg.model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    if args.checkpoint is not None:
        missing, unexpected = load_checkpoint(model, args.checkpoint, device)
        print("Missing keys:", missing)
        print("Unexpected keys:", unexpected)

    data_loader = build_loader_from_cfg(
        cfg,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    summary = analyze_stage_anisotropy(
        model,
        data_loader,
        num_batches=args.num_batches,
        output_path=args.output,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
