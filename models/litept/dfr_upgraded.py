import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScorePredictor(nn.Module):
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(channels + 2, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
        )

    def forward(self, feat, time_embed, geometry_embed):
        return self.net(torch.cat([feat, time_embed, geometry_embed], dim=-1))


class TransitionAwareManifoldDiffusionRegularizer(nn.Module):
    def __init__(
        self,
        channels,
        num_steps=12,
        hidden_channels=None,
        lambda_diff=0.1,
        lambda_consistency=0.05,
        beta_start=1e-4,
        beta_end=0.02,
        geometry_bias=1.5,
        anisotropic_strength=1.25,
        pca_downsample=2048,
        pca_power_iters=2,
        enable_feature_aug=True,
        feature_aug_p=0.5,
        ema_decay=0.99,
    ):
        super().__init__()
        self.channels = int(channels)
        self.num_steps = int(num_steps)
        self.lambda_diff = float(lambda_diff)
        self.lambda_consistency = float(lambda_consistency)
        self.geometry_bias = float(geometry_bias)
        self.anisotropic_strength = float(anisotropic_strength)
        self.pca_downsample = int(pca_downsample)
        self.pca_power_iters = int(pca_power_iters)
        self.enable_feature_aug = enable_feature_aug
        self.feature_aug_p = float(feature_aug_p)
        self.ema_decay = float(ema_decay)

        assert self.num_steps > 0
        assert self.channels > 0
        assert self.pca_downsample > 0
        assert self.pca_power_iters > 0
        assert 0.0 <= self.feature_aug_p <= 1.0

        betas = torch.linspace(beta_start, beta_end, steps=self.num_steps, dtype=torch.float32)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        self.register_buffer(
            "alpha_bars",
            torch.cat([torch.ones(1, dtype=torch.float32), alpha_bars], dim=0),
            persistent=False,
        )

        hidden_channels = hidden_channels or max(self.channels // 2, 32)
        self.student_head = ScorePredictor(self.channels, hidden_channels)
        self.teacher_head = copy.deepcopy(self.student_head)
        self.teacher_head.requires_grad_(False)
        self.teacher_head.eval()

    @torch.no_grad()
    def _ema_update_teacher(self):
        for teacher_param, student_param in zip(
            self.teacher_head.parameters(), self.student_head.parameters()
        ):
            teacher_param.data.mul_(self.ema_decay).add_(
                student_param.data, alpha=1.0 - self.ema_decay
            )

    @torch.no_grad()
    def _compute_geometry_scores(self, feat, batch):
        num_clouds = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        feat_norm = feat.float().norm(dim=-1)
        counts = torch.bincount(batch, minlength=num_clouds).clamp_min(1).to(feat_norm.dtype)
        sums = torch.bincount(batch, weights=feat_norm, minlength=num_clouds)
        sumsq = torch.bincount(batch, weights=feat_norm * feat_norm, minlength=num_clouds)
        mean = sums / counts
        var = (sumsq / counts - mean * mean).clamp_min(0.0)
        reference = var.mean().detach() + 1e-6
        scores = var / (var + reference)
        return scores

    @torch.no_grad()
    def _sample_timesteps(self, feat, batch):
        geometry_scores = self._compute_geometry_scores(feat, batch)
        rand = torch.rand_like(geometry_scores)
        exponent = 1.0 / (1.0 + self.geometry_bias * geometry_scores)
        scaled = rand.pow(exponent)
        timesteps = torch.ceil(scaled * self.num_steps).long().clamp_(1, self.num_steps)
        return timesteps[batch], timesteps, geometry_scores

    def _subsample_cloud_feat(self, feat):
        if feat.shape[0] <= self.pca_downsample:
            return feat
        indices = torch.linspace(
            0,
            feat.shape[0] - 1,
            steps=self.pca_downsample,
            device=feat.device,
        ).long()
        return feat.index_select(0, indices)

    @torch.no_grad()
    def _estimate_principal_directions(self, feat, batch):
        num_clouds = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        cloud_directions = []
        anisotropy_ratios = []
        for cloud_idx in range(num_clouds):
            cloud_feat = feat[batch == cloud_idx].float()
            if cloud_feat.shape[0] == 0:
                direction = feat.new_zeros(self.channels, dtype=torch.float32)
                direction[0] = 1.0
                ratio = feat.new_tensor(0.0, dtype=torch.float32)
                cloud_directions.append(direction)
                anisotropy_ratios.append(ratio)
                continue

            cloud_feat = self._subsample_cloud_feat(cloud_feat)
            cloud_feat = cloud_feat - cloud_feat.mean(dim=0, keepdim=True)
            cloud_energy = cloud_feat.pow(2).mean(dim=0)
            if cloud_energy.sum() < 1e-6:
                direction = feat.new_zeros(self.channels, dtype=torch.float32)
                direction[0] = 1.0
                ratio = feat.new_tensor(0.0, dtype=torch.float32)
            else:
                direction = F.normalize(cloud_energy, dim=0)
                for _ in range(self.pca_power_iters):
                    direction = cloud_feat.t().matmul(cloud_feat.matmul(direction))
                    direction = F.normalize(direction, dim=0)

                projected = cloud_feat.matmul(direction)
                principal_var = projected.pow(2).mean()
                total_var = cloud_feat.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
                ratio = (principal_var / total_var).clamp(0.0, 1.0)

            cloud_directions.append(direction)
            anisotropy_ratios.append(ratio)

        return torch.stack(cloud_directions, dim=0), torch.stack(anisotropy_ratios, dim=0)

    @torch.no_grad()
    def _sample_anisotropic_noise(self, feat, batch):
        cloud_directions, anisotropy_ratios = self._estimate_principal_directions(feat, batch)
        point_directions = cloud_directions[batch]
        point_ratios = anisotropy_ratios[batch].unsqueeze(-1)

        base_noise = torch.randn_like(feat)
        parallel_noise = (base_noise * point_directions).sum(dim=-1, keepdim=True) * point_directions
        orthogonal_noise = base_noise - parallel_noise

        gain = 1.0 + self.anisotropic_strength * point_ratios
        normalizer = torch.sqrt(
            feat.new_tensor(self.channels - 1.0) + gain.pow(2)
        ) / math.sqrt(float(self.channels))
        noise = (orthogonal_noise + gain * parallel_noise) / normalizer.clamp_min(1e-6)
        return noise, anisotropy_ratios, gain.squeeze(-1)

    def forward(self, point):
        feat = point.feat
        batch = point.batch

        feat_fp32 = feat.float()
        point_timesteps, cloud_timesteps, geometry_scores = self._sample_timesteps(feat_fp32, batch)
        alpha_bar = self.alpha_bars[point_timesteps].to(device=feat.device, dtype=feat_fp32.dtype).unsqueeze(-1)
        noise, anisotropy_ratios, gains = self._sample_anisotropic_noise(feat_fp32, batch)
        feat_noisy = (alpha_bar.sqrt() * feat_fp32 + (1.0 - alpha_bar).sqrt() * noise).to(feat.dtype)

        time_embed = (point_timesteps.float() / float(self.num_steps)).to(feat.dtype).unsqueeze(-1)
        geometry_embed = geometry_scores[batch].to(feat.dtype).unsqueeze(-1)

        student_pred = self.student_head(feat_noisy, time_embed, geometry_embed)
        denoise_loss = F.mse_loss(student_pred.float(), noise.float())

        with torch.no_grad():
            teacher_pred = self.teacher_head(
                feat_noisy.detach(), time_embed.detach(), geometry_embed.detach()
            )
        consistency_loss = F.mse_loss(student_pred.float(), teacher_pred.float())

        if self.enable_feature_aug and (
            self.feature_aug_p >= 1.0
            or torch.rand(1, device=feat.device).item() < self.feature_aug_p
        ):
            point.feat = feat_noisy
            if "sparse_conv_feat" in point.keys():
                point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)

        total_loss = self.lambda_diff * denoise_loss + self.lambda_consistency * consistency_loss
        self._ema_update_teacher()

        aux_outputs = dict(
            tamdr_loss=total_loss,
            tamdr_denoise_loss=denoise_loss.detach(),
            tamdr_consistency_loss=consistency_loss.detach(),
            tamdr_timestep_mean=cloud_timesteps.float().mean().detach(),
            tamdr_geometry_score=geometry_scores.mean().detach(),
            tamdr_anisotropy_ratio=anisotropy_ratios.mean().detach(),
            tamdr_parallel_gain=gains.mean().detach(),
        )
        return point, aux_outputs
