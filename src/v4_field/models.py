
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def group_norm(channels: int) -> nn.GroupNorm:
    groups = min(8, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, channels: int):
        super().__init__()
        self.to_gamma_beta = nn.Linear(cond_dim, channels * 2)
        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x * (1.0 + gamma) + beta


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = group_norm(out_ch)
        self.film1 = FiLM(cond_dim, out_ch) if cond_dim else None
        self.film2 = FiLM(cond_dim, out_ch) if cond_dim else None
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        x = self.norm1(self.conv1(x))
        if self.film1 is not None and cond is not None:
            x = self.film1(x, cond)
        x = F.gelu(x)
        x = self.norm2(self.conv2(x))
        if self.film2 is not None and cond is not None:
            x = self.film2(x, cond)
        return F.gelu(x + residual)


class BottleneckAttention(nn.Module):
    def __init__(self, channels: int, heads: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        y = self.norm(tokens)
        y, _ = self.attn(y, y, y, need_weights=False)
        tokens = tokens + y
        return tokens.transpose(1, 2).reshape(b, c, h, w)


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int = 16, modes2: int = 16):
        super().__init__()
        self.modes1 = int(modes1)
        self.modes2 = int(modes2)
        scale = 1.0 / max(in_channels * out_channels, 1)
        self.weights1 = nn.Parameter(scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(scale * torch.randn(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    @staticmethod
    def compl_mul2d(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, self.weights1.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.modes1, h)
        m2 = min(self.modes2, w // 2 + 1)
        out_ft[:, :, :m1, :m2] = self.compl_mul2d(x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2])
        out_ft[:, :, -m1:, :m2] = self.compl_mul2d(x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2])
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class FNOBlock(nn.Module):
    def __init__(self, channels: int, modes: int, cond_dim: int | None = None):
        super().__init__()
        self.spectral = SpectralConv2d(channels, channels, modes, modes)
        self.pointwise = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(1, channels)
        self.film = nn.Linear(cond_dim, channels * 2) if cond_dim else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=1)
            y = y * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.gelu(y + x)


class UFNOBlock(nn.Module):
    """Parallel local and spectral paths used by the hybrid U-FNO backbone."""

    def __init__(self, channels: int, modes: int, cond_dim: int | None = None):
        super().__init__()
        self.global_path = FNOBlock(channels, modes, cond_dim)
        self.local_path = ConvBlock(channels, channels, cond_dim)
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        self.mix = nn.Conv2d(channels * 2, channels, 1)
        self.norm = group_norm(channels)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        global_features = self.global_path(x, cond)
        local_features = self.local_path(x, cond)
        joined = torch.cat([global_features, local_features], dim=1)
        gate = torch.sigmoid(self.gate(joined))
        fused = gate * global_features + (1.0 - gate) * local_features
        return F.gelu(self.norm(self.mix(torch.cat([fused, x], dim=1))) + x)


class GlobalFNOFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", use_attention: bool = False, modes: int = 16, layers: int = 4):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.out_clusters = out_clusters
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.input_proj = nn.Conv2d(in_channels + extra, base_channels, 1)
        self.blocks = nn.ModuleList([FNOBlock(base_channels, modes, cond_dim) for _ in range(layers)])
        self.local = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
        )
        self.mask_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.sdf_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        nn.init.constant_(self.mask_head.bias, -2.0)
        nn.init.constant_(self.width_head.bias, -4.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            b, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(b, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        x = self.input_proj(field)
        for block in self.blocks:
            x = block(x, cond_arg)
        x = self.local(x) + x
        return {
            "mask_logits": self.mask_head(x),
            "sdf": torch.tanh(self.sdf_head(x)),
            "width": F.softplus(self.width_head(x)),
        }


class GlobalUNOFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", use_attention: bool = False, modes: int = 12):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.out_clusters = out_clusters
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.input_proj = nn.Conv2d(in_channels + extra, base_channels, 1)
        self.enc1 = FNOBlock(base_channels, modes, cond_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1)
        self.enc2 = FNOBlock(base_channels * 2, modes, cond_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1)
        self.bottleneck = FNOBlock(base_channels * 4, max(4, modes // 2), cond_dim)
        self.attn = BottleneckAttention(base_channels * 4) if use_attention else nn.Identity()
        self.up2 = nn.Conv2d(base_channels * 4 + base_channels * 2, base_channels * 2, 1)
        self.dec2 = FNOBlock(base_channels * 2, modes, cond_dim)
        self.up1 = nn.Conv2d(base_channels * 2 + base_channels, base_channels, 1)
        self.dec1 = FNOBlock(base_channels, modes, cond_dim)
        self.local = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
        )
        self.mask_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.sdf_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        nn.init.constant_(self.mask_head.bias, -2.0)
        nn.init.constant_(self.width_head.bias, -4.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            b, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(b, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        x1 = self.enc1(self.input_proj(field), cond_arg)
        x2 = self.enc2(F.gelu(self.down1(x1)), cond_arg)
        xb = self.attn(self.bottleneck(F.gelu(self.down2(x2)), cond_arg))
        y2 = F.interpolate(xb, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y2 = self.dec2(self.up2(torch.cat([y2, x2], dim=1)), cond_arg)
        y1 = F.interpolate(y2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.dec1(self.up1(torch.cat([y1, x1], dim=1)), cond_arg)
        y1 = self.local(y1) + y1
        return {
            "mask_logits": self.mask_head(y1),
            "sdf": torch.tanh(self.sdf_head(y1)),
            "width": F.softplus(self.width_head(y1)),
        }


class GlobalUFNOFiLM(nn.Module):
    """U-shaped hybrid operator with parallel local and Fourier paths."""

    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", use_attention: bool = False, modes: int = 12):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.out_clusters = out_clusters
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.input_proj = nn.Conv2d(in_channels + extra, base_channels, 1)
        self.enc1 = UFNOBlock(base_channels, modes, cond_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 3, stride=2, padding=1)
        self.enc2 = UFNOBlock(base_channels * 2, modes, cond_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 3, stride=2, padding=1)
        self.bottleneck = UFNOBlock(base_channels * 4, max(4, modes // 2), cond_dim)
        self.attn = BottleneckAttention(base_channels * 4) if use_attention else nn.Identity()
        self.up2 = nn.Conv2d(base_channels * 6, base_channels * 2, 1)
        self.dec2 = UFNOBlock(base_channels * 2, modes, cond_dim)
        self.up1 = nn.Conv2d(base_channels * 3, base_channels, 1)
        self.dec1 = UFNOBlock(base_channels, modes, cond_dim)
        self.mask_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.sdf_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        nn.init.constant_(self.mask_head.bias, -2.0)
        nn.init.constant_(self.width_head.bias, -4.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            b, _, h, w = field.shape
            field = torch.cat([field, vec[:, :, None, None].expand(b, vec.shape[1], h, w)], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        x1 = self.enc1(self.input_proj(field), cond_arg)
        x2 = self.enc2(F.gelu(self.down1(x1)), cond_arg)
        xb = self.attn(self.bottleneck(F.gelu(self.down2(x2)), cond_arg))
        y2 = F.interpolate(xb, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y2 = self.dec2(self.up2(torch.cat([y2, x2], dim=1)), cond_arg)
        y1 = F.interpolate(y2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.dec1(self.up1(torch.cat([y1, x1], dim=1)), cond_arg)
        return {
            "mask_logits": self.mask_head(y1),
            "sdf": torch.tanh(self.sdf_head(y1)),
            "width": F.softplus(self.width_head(y1)),
        }


class GlobalLatentDeepONetFiLM(nn.Module):
    """Latent branch-trunk operator with geometry, SDF, and width output heads."""

    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", use_attention: bool = False, basis_dim: int | None = None):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.out_clusters = out_clusters
        self.basis_dim = int(basis_dim or max(16, base_channels * 2))
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.enc1 = ConvBlock(in_channels + extra, base_channels, cond_dim)
        self.enc2 = ConvBlock(base_channels, base_channels * 2, cond_dim)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4, cond_dim)
        self.enc4 = ConvBlock(base_channels * 4, base_channels * 4, cond_dim)
        latent_dim = base_channels * 8
        self.branch = nn.Sequential(
            nn.Linear(latent_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        self.mask_coeff = nn.Linear(base_channels * 4, out_clusters * self.basis_dim)
        self.sdf_coeff = nn.Linear(base_channels * 4, out_clusters * self.basis_dim)
        self.width_coeff = nn.Linear(base_channels * 4, out_clusters * self.basis_dim)
        self.trunk = nn.Sequential(
            nn.Linear(2, base_channels * 2), nn.GELU(),
            nn.Linear(base_channels * 2, base_channels * 2), nn.GELU(),
            nn.Linear(base_channels * 2, self.basis_dim),
        )
        self.bias_head = nn.Linear(base_channels * 4, out_clusters * 3)
        self.register_buffer("coord_cache", torch.empty(0), persistent=False)
        nn.init.zeros_(self.bias_head.bias)
        with torch.no_grad():
            self.bias_head.bias[:out_clusters].fill_(-2.0)
            self.bias_head.bias[2 * out_clusters:].fill_(-4.0)

    def _coords(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.coord_cache.numel() == h * w * 2 and self.coord_cache.device == device and self.coord_cache.dtype == dtype:
            return self.coord_cache.view(h * w, 2)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
            indexing="ij",
        )
        self.coord_cache = torch.stack([xx, yy], dim=-1).reshape(h * w, 2).detach()
        return self.coord_cache

    def _expand(self, coeff_head: nn.Linear, latent: torch.Tensor, trunk: torch.Tensor, h: int, w: int) -> torch.Tensor:
        coeff = coeff_head(latent).view(latent.shape[0], self.out_clusters, self.basis_dim)
        values = torch.einsum("bck,nk->bcn", coeff, trunk) / (self.basis_dim ** 0.5)
        return values.view(latent.shape[0], self.out_clusters, h, w)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            b, _, h, w = field.shape
            field = torch.cat([field, vec[:, :, None, None].expand(b, vec.shape[1], h, w)], dim=1)
            cond_arg = None
        else:
            b, _, h, w = field.shape
            cond_arg = cond if self.conditioning == "film" else None
        e1 = self.enc1(field, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        e4 = self.enc4(F.max_pool2d(e3, 2), cond_arg)
        pooled = torch.cat([F.adaptive_avg_pool2d(e4, 1).flatten(1), cond], dim=1)
        latent = self.branch(pooled)
        trunk = F.layer_norm(self.trunk(self._coords(h, w, field.device, field.dtype)), (self.basis_dim,))
        bias = self.bias_head(latent).view(b, 3, self.out_clusters, 1, 1)
        mask = self._expand(self.mask_coeff, latent, trunk, h, w) + bias[:, 0]
        sdf = self._expand(self.sdf_coeff, latent, trunk, h, w) + bias[:, 1]
        width = self._expand(self.width_coeff, latent, trunk, h, w) + bias[:, 2]
        return {"mask_logits": mask, "sdf": torch.tanh(sdf), "width": F.softplus(width)}


class GlobalResUNetFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 32, conditioning: str = "film", use_attention: bool = False):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.out_clusters = out_clusters
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        self.enc1 = ConvBlock(in_channels + extra, base_channels, cond_dim)
        self.enc2 = ConvBlock(base_channels, base_channels * 2, cond_dim)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4, cond_dim)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 4, cond_dim)
        self.attn = BottleneckAttention(base_channels * 4) if use_attention else nn.Identity()
        self.dec2 = ConvBlock(base_channels * 4 + base_channels * 2, base_channels * 2, cond_dim)
        self.dec1 = ConvBlock(base_channels * 2 + base_channels, base_channels, cond_dim)
        self.mask_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.sdf_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        nn.init.constant_(self.mask_head.bias, -2.0)
        nn.init.constant_(self.width_head.bias, -4.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            b, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(b, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        e1 = self.enc1(field, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        b = self.bottleneck(e3, cond_arg)
        b = self.attn(b)
        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond_arg)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond_arg)
        return {
            "mask_logits": self.mask_head(d1),
            "sdf": torch.tanh(self.sdf_head(d1)),
            "width": F.softplus(self.width_head(d1)),
        }


GLOBAL_BACKBONES = {
    "direct": GlobalResUNetFiLM,
    "fno": GlobalFNOFiLM,
    "uno": GlobalUNOFiLM,
    "ufno": GlobalUFNOFiLM,
    "deeponet": GlobalLatentDeepONetFiLM,
}


def get_global_model_class(name: str) -> type[nn.Module]:
    try:
        return GLOBAL_BACKBONES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported global-field architecture: {name}") from exc
