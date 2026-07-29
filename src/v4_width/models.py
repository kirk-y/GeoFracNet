from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from v4_field.models import ConvBlock, BottleneckAttention


class WidthResUNetFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        nn.init.constant_(self.width_head.bias, -2.0)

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
        b = self.attn(self.bottleneck(e3, cond_arg))
        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond_arg)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond_arg)
        return {"width": torch.sigmoid(self.width_head(d1)) * self.width_scale}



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


class WidthFNOFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 32, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False, modes: int = 16, layers: int = 4):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
        self.out_clusters = out_clusters
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        self.input_proj = nn.Conv2d(in_channels + extra, base_channels, 1)
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.blocks = nn.ModuleList([FNOBlock(base_channels, modes, cond_dim) for _ in range(layers)])
        self.local = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
        )
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.pressure_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.width_head.bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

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
        width = torch.sigmoid(self.width_head(x)) * self.width_scale
        pressure = self.pressure_head(x)
        macro = torch.sigmoid(self.macro_head(cond)).view(-1, self.out_clusters, 2) * self.width_scale
        return {"width": width, "macro": macro, "pressure": pressure}


class WidthUNOFiLM(nn.Module):
    """U-shaped neural-operator backbone for geometry-conditioned width fields."""
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 32, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False, modes: int = 12):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.up2 = nn.Conv2d(base_channels * 4 + base_channels * 2, base_channels * 2, 1)
        self.dec2 = FNOBlock(base_channels * 2, modes, cond_dim)
        self.up1 = nn.Conv2d(base_channels * 2 + base_channels, base_channels, 1)
        self.dec1 = FNOBlock(base_channels, modes, cond_dim)
        self.local = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
        )
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.width_head.bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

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
        xb = self.bottleneck(F.gelu(self.down2(x2)), cond_arg)
        y2 = F.interpolate(xb, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        y2 = self.dec2(self.up2(torch.cat([y2, x2], dim=1)), cond_arg)
        y1 = F.interpolate(y2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.dec1(self.up1(torch.cat([y1, x1], dim=1)), cond_arg)
        y1 = self.local(y1) + y1
        width = torch.sigmoid(self.width_head(y1)) * self.width_scale
        macro = torch.sigmoid(self.macro_head(cond)).view(-1, self.out_clusters, 2) * self.width_scale
        return {"width": width, "macro": macro}


class WidthUFNOFiLM(nn.Module):
    """U-shaped width operator with parallel local and Fourier paths."""

    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 24, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False, modes: int = 12):
        super().__init__()
        from v4_field.models import UFNOBlock

        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.width_head.bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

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
        width = torch.sigmoid(self.width_head(y1)) * self.width_scale
        macro = torch.sigmoid(self.macro_head(cond)).view(-1, self.out_clusters, 2) * self.width_scale
        return {"width": width, "macro": macro}


class WaveletMixBlock(nn.Module):
    """Haar-style low/high-frequency mixing block for quick WNO screening."""
    def __init__(self, channels: int, cond_dim: int | None = None):
        super().__init__()
        self.low = nn.Sequential(
            nn.Conv2d(channels, channels, 1), nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.high = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels), nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.mix = nn.Conv2d(channels * 2, channels, 1)
        self.norm = nn.GroupNorm(1, channels)
        self.film = nn.Linear(cond_dim, channels * 2) if cond_dim else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        low = F.avg_pool2d(x, 2, ceil_mode=True)
        low = self.low(low)
        low = F.interpolate(low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        high = self.high(x - F.interpolate(F.avg_pool2d(x, 2, ceil_mode=True), size=x.shape[-2:], mode="bilinear", align_corners=False))
        y = self.norm(self.mix(torch.cat([low, high], dim=1)))
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=1)
            y = y * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        return F.gelu(y + x)


class WidthWaveletLiteFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 32, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False, layers: int = 5):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
        self.out_clusters = out_clusters
        self.vec_encoder = nn.Sequential(
            nn.Linear(vec_dim, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
        )
        extra = vec_dim if conditioning == "concat" else 0
        cond_dim = base_channels * 4 if conditioning == "film" else None
        self.input_proj = nn.Conv2d(in_channels + extra, base_channels, 1)
        self.blocks = nn.ModuleList([WaveletMixBlock(base_channels, cond_dim) for _ in range(layers)])
        self.local = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1), nn.GELU(),
        )
        self.width_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.width_head.bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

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
        width = torch.sigmoid(self.width_head(x)) * self.width_scale
        macro = torch.sigmoid(self.macro_head(cond)).view(-1, self.out_clusters, 2) * self.width_scale
        return {"width": width, "macro": macro}


class WidthLatentDeepONetFiLM(nn.Module):
    """Latent DeepONet-style width predictor for fixed-grid operator screening.

    The branch net encodes the geometry-conditioned input field and vector features
    into per-cluster basis coefficients. The trunk net maps coordinates to basis
    functions, then the model reconstructs dense width fields by a low-rank sum.
    """
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 32, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False, basis_dim: int | None = None):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.branch = nn.Sequential(
            nn.Linear(base_channels * 8, base_channels * 4), nn.GELU(), nn.LayerNorm(base_channels * 4),
            nn.Linear(base_channels * 4, out_clusters * self.basis_dim),
        )
        self.trunk = nn.Sequential(
            nn.Linear(2, base_channels * 2), nn.GELU(),
            nn.Linear(base_channels * 2, base_channels * 2), nn.GELU(),
            nn.Linear(base_channels * 2, self.basis_dim),
        )
        self.bias_head = nn.Sequential(
            nn.Linear(base_channels * 8, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters),
        )
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 8, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        self.register_buffer("coord_cache", torch.empty(0), persistent=False)
        nn.init.normal_(self.branch[-1].weight, mean=0.0, std=0.02)
        nn.init.constant_(self.branch[-1].bias, 0.0)
        nn.init.constant_(self.bias_head[-1].bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

    def _coords(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.coord_cache.numel() == h * w * 2 and self.coord_cache.device == device and self.coord_cache.dtype == dtype:
            return self.coord_cache.view(h * w, 2)
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
            indexing="ij",
        )
        coords = torch.stack([xx, yy], dim=-1).view(h * w, 2)
        self.coord_cache = coords.detach()
        return coords

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            bsz, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(bsz, vec.shape[1], h, w)
            field_in = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            bsz, _, h, w = field.shape
            field_in = field
            cond_arg = cond
        else:
            bsz, _, h, w = field.shape
            field_in = field
            cond_arg = None
        e1 = self.enc1(field_in, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        e4 = self.enc4(F.max_pool2d(e3, 2), cond_arg)
        pooled = torch.cat([F.adaptive_avg_pool2d(e4, 1).flatten(1), cond], dim=1)
        coeff = self.branch(pooled).view(bsz, self.out_clusters, self.basis_dim)
        trunk = self.trunk(self._coords(h, w, field.device, field.dtype))
        trunk = F.layer_norm(trunk, (self.basis_dim,))
        logits = torch.einsum("bck,nk->bcn", coeff, trunk) / (self.basis_dim ** 0.5)
        logits = logits.view(bsz, self.out_clusters, h, w)
        bias = self.bias_head(pooled).view(bsz, self.out_clusters, 1, 1)
        width = torch.sigmoid(logits + bias) * self.width_scale
        macro = torch.sigmoid(self.macro_head(pooled)).view(-1, self.out_clusters, 2) * self.width_scale
        return {"width": width, "macro": macro, "coeff": coeff}


class WidthShapeScaleResUNetFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 16, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.shape_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.scale_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters),
        )
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.shape_head.bias, 0.0)
        nn.init.constant_(self.scale_head[-1].bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            bsz, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(bsz, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        e1 = self.enc1(field, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        b = self.attn(self.bottleneck(e3, cond_arg))
        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond_arg)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond_arg)
        shape = torch.sigmoid(self.shape_head(d1))
        scale = torch.sigmoid(self.scale_head(cond)) * self.width_scale
        macro = torch.sigmoid(self.macro_head(cond)).view(-1, self.out_clusters, 2) * self.width_scale
        width = shape * scale[:, :, None, None]
        return {"width": width, "shape": shape, "scale": scale, "macro": macro}


class WidthShapeScaleTaperResUNetFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 16, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.shape_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.taper_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.scale_head = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters),
        )
        nn.init.constant_(self.shape_head.bias, 0.0)
        nn.init.constant_(self.taper_head.bias, 0.0)
        nn.init.constant_(self.scale_head[-1].bias, -2.0)

    @staticmethod
    def _extract_boundary_prior(field: torch.Tensor, out_clusters: int) -> torch.Tensor:
        boundary = field[:, out_clusters * 5:out_clusters * 6]
        final_mask = field[:, out_clusters * 3:out_clusters * 4]
        boundary = torch.clamp(boundary, min=0.0)
        flat = boundary.flatten(2)
        denom = flat.amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
        boundary_norm = (flat / denom).view_as(boundary)
        return boundary_norm * (final_mask > 0.5).float()

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            bsz, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(bsz, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        e1 = self.enc1(field, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        b = self.attn(self.bottleneck(e3, cond_arg))
        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond_arg)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond_arg)
        shape = torch.sigmoid(self.shape_head(d1))
        taper_residual = torch.sigmoid(self.taper_head(d1))
        boundary_prior = self._extract_boundary_prior(field, self.out_clusters)
        taper = boundary_prior * taper_residual
        scale = torch.sigmoid(self.scale_head(cond)) * self.width_scale
        width = shape * taper * scale[:, :, None, None]
        return {"width": width, "shape": shape, "scale": scale, "taper": taper, "boundary_prior": boundary_prior}


class WidthShapeScaleGeomScaleResUNetFiLM(nn.Module):
    def __init__(self, in_channels: int, vec_dim: int, out_clusters: int, base_channels: int = 16, conditioning: str = "film", width_scale: float = 0.05, use_attention: bool = False):
        super().__init__()
        if conditioning not in {"none", "concat", "film"}:
            raise ValueError(f"unsupported conditioning: {conditioning}")
        self.conditioning = conditioning
        self.width_scale = float(width_scale)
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
        self.shape_head = nn.Conv2d(base_channels, out_clusters, 1)
        self.scale_head = nn.Sequential(
            nn.Linear(base_channels * 5, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters),
        )
        self.macro_head = nn.Sequential(
            nn.Linear(base_channels * 5, base_channels * 2), nn.GELU(), nn.LayerNorm(base_channels * 2),
            nn.Linear(base_channels * 2, out_clusters * 2),
        )
        nn.init.constant_(self.shape_head.bias, 0.0)
        nn.init.constant_(self.scale_head[-1].bias, -2.0)
        nn.init.constant_(self.macro_head[-1].bias, -2.0)

    def forward(self, field: torch.Tensor, vec: torch.Tensor) -> dict[str, torch.Tensor]:
        cond = self.vec_encoder(vec)
        if self.conditioning == "concat":
            bsz, _, h, w = field.shape
            vec_map = vec[:, :, None, None].expand(bsz, vec.shape[1], h, w)
            field = torch.cat([field, vec_map], dim=1)
            cond_arg = None
        elif self.conditioning == "film":
            cond_arg = cond
        else:
            cond_arg = None
        e1 = self.enc1(field, cond_arg)
        e2 = self.enc2(F.max_pool2d(e1, 2), cond_arg)
        e3 = self.enc3(F.max_pool2d(e2, 2), cond_arg)
        b = self.attn(self.bottleneck(e3, cond_arg))
        d2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond_arg)
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond_arg)
        shape = torch.sigmoid(self.shape_head(d1))
        geom = F.adaptive_avg_pool2d(d1, 1).flatten(1)
        fused = torch.cat([cond, geom], dim=1)
        scale = torch.sigmoid(self.scale_head(fused)) * self.width_scale
        macro = torch.sigmoid(self.macro_head(fused)).view(-1, self.out_clusters, 2) * self.width_scale
        width = shape * scale[:, :, None, None]
        return {"width": width, "shape": shape, "scale": scale, "macro": macro, "geom_latent": geom}


WIDTH_BACKBONES = {
    "direct": WidthResUNetFiLM,
    "fno": WidthFNOFiLM,
    "uno": WidthUNOFiLM,
    "ufno": WidthUFNOFiLM,
    "wno_lite": WidthWaveletLiteFiLM,
    "deeponet": WidthLatentDeepONetFiLM,
    "shapescale": WidthShapeScaleResUNetFiLM,
    "shapescale_taper": WidthShapeScaleTaperResUNetFiLM,
    "shapescale_geomscale": WidthShapeScaleGeomScaleResUNetFiLM,
}


def get_width_model_class(name: str) -> type[nn.Module]:
    try:
        return WIDTH_BACKBONES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported width architecture: {name}") from exc
