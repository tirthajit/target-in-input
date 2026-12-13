"""ViT-Tiny encoder with the three TFPP heads, for 2D images.

Mirrors the 3D design where it matters for the replication:
  * localization and parameter heads are MLPs (hidden 512, GELU) on a pooled
    multi-scale vector (here: mean-pooled tokens from four depths, concatenated);
  * a parameter head predicts K = n_params + 1 classes per patch, identity included;
  * reconstruction is decoded from tokens by one of three decoders:
      'mlp'   per-token MLP on the final tokens (Phase 0 default);
      'skip'  per-token MLP on tokens concatenated from the four tapped depths, a stand-in
              for UNETR's skip connections from shallow encoder stages;
      'tf'    MAE-style transformer decoder (linear, position embedding, `dec_depth` blocks).
`rec_heads=k` (Phase 3, 'mlp' decoder only) gives k reconstruction decoders, one per fold, so the
folds of a composition share the encoder but not the pixel decoder; forward then also returns every
decoder's output as 'rec_all', and train.py picks each pixel from the decoder of the fold that
damaged its patch.
`head_mode='token'` swaps the global heads for per-cell linear heads on tokens pooled
onto the perturbation grid.

Only the encoder (ViTEncoder) is evaluated and saved; its parameter names are unchanged
since Phase 0, so Phase 0 checkpoints load into this version.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """Fixed 2D sin-cos position embedding (MAE style), shape (grid*grid, dim)."""
    assert dim % 4 == 0, "embedding dim must be divisible by 4"
    ys, xs = torch.meshgrid(
        torch.arange(grid, dtype=torch.float32), torch.arange(grid, dtype=torch.float32), indexing="ij"
    )
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))
    parts = []
    for pos in (ys.flatten(), xs.flatten()):
        o = pos[:, None] * omega[None, :]
        parts += [torch.sin(o), torch.cos(o)]
    return torch.cat(parts, dim=1)


def _init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        nn.init.xavier_uniform_(m.weight.view(m.weight.shape[0], -1))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.norm2(x))


class ViTEncoder(nn.Module):
    """Plain ViT without a class token. ViT-Tiny = dim 192, depth 12, 3 heads."""

    def __init__(self, img_size=32, patch=4, in_ch=3, dim=192, depth=12, heads=3, taps=None):
        super().__init__()
        assert img_size % patch == 0
        self.patch, self.in_ch, self.dim = patch, in_ch, dim
        self.grid = img_size // patch
        self.embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.register_buffer("pos", sincos_2d(dim, self.grid).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        if taps is None:  # four evenly spaced depths ending at the last block
            taps = sorted({max(1, round(depth * f)) for f in (0.25, 0.5, 0.75, 1.0)})
        self.taps = tuple(taps)
        self.tap_norms = nn.ModuleList([nn.LayerNorm(dim) for _ in self.taps])
        self.apply(_init)

    def forward(self, x: torch.Tensor, return_taps: bool = False):
        """Final tokens (B, N, D), the pooled multi-depth vector (B, D * len(taps)) and,
        with return_taps, the raw token tensors at the tapped depths."""
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        tapped = []
        for i, blk in enumerate(self.blocks, start=1):
            t = blk(t)
            if i in self.taps:
                tapped.append(t)
        tokens = self.norm(t)
        z_multi = torch.cat([nrm(h).mean(1) for nrm, h in zip(self.tap_norms, tapped)], dim=1)
        if return_taps:
            return tokens, z_multi, tapped
        return tokens, z_multi

    @torch.no_grad()
    def features(self, x: torch.Tensor):
        """Evaluation features: mean of final tokens (B, D) and the multi-depth vector."""
        tokens, z_multi = self.forward(x)
        return tokens.mean(1), z_multi

    @torch.no_grad()
    def features_layers(self, x: torch.Tensor) -> list:
        """Mean-pooled tokens after the patch embedding, after every block, and after the
        final norm: a list of (layer name, (B, D)) pairs for layer-wise probes."""
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        out = [("embed", t.mean(1))]
        for i, blk in enumerate(self.blocks, start=1):
            t = blk(t)
            out.append((f"block{i}", t.mean(1)))
        out.append(("final", self.norm(t).mean(1)))
        return out

    @torch.no_grad()
    def token_features(self, x: torch.Tensor):
        """Per-token features: final tokens (B, N, D) and normed tapped tokens concatenated (B, N, D*k)."""
        tokens, _, tapped = self.forward(x, return_taps=True)
        multi = torch.cat([nrm(h) for nrm, h in zip(self.tap_norms, tapped)], dim=-1)
        return tokens, multi


class TFPP2D(nn.Module):
    """Encoder + reconstruction decoder + localization head + one parameter head per fold.

    fold_classes: {fold name: number of classes incl. identity}, only for folds with a head.
    """

    def __init__(self, n_grid: int, fold_classes: dict, head_mode: str = "global", hid: int = 512,
                 decoder: str = "mlp", dec_depth: int = 2, dec_dim: int = 128, rec_heads: int = 1, **enc_kw):
        super().__init__()
        self.enc = ViTEncoder(**enc_kw)  # built first: its initialisation depends only on the seed
        D, ps, C, g = self.enc.dim, self.enc.patch, self.enc.in_ch, self.enc.grid
        assert g % n_grid == 0, f"token grid {g} must be divisible by the perturbation grid {n_grid}"
        self.n_grid, self.P, self.head_mode = n_grid, n_grid * n_grid, head_mode
        self.fold_classes = dict(fold_classes)
        self.decoder = decoder
        zdim = D * len(self.enc.taps)
        out_pix = ps * ps * C
        if decoder == "mlp":
            self.dec = nn.Sequential(nn.Linear(D, hid), nn.GELU(), nn.Linear(hid, out_pix))
        elif decoder == "skip":
            self.dec_norm = nn.LayerNorm(zdim)
            self.dec = nn.Sequential(nn.Linear(zdim, hid), nn.GELU(), nn.Linear(hid, out_pix))
        elif decoder == "tf":
            assert dec_dim % 32 == 0, "--dec-dim must be a multiple of 32"
            self.dec_embed = nn.Linear(D, dec_dim)
            self.register_buffer("dec_pos", sincos_2d(dec_dim, g).unsqueeze(0), persistent=False)
            self.dec_blocks = nn.ModuleList([Block(dec_dim, dec_dim // 32) for _ in range(dec_depth)])
            self.dec_norm = nn.LayerNorm(dec_dim)
            self.dec = nn.Linear(dec_dim, out_pix)
        else:
            raise ValueError(f"unknown decoder {decoder!r}")
        if rec_heads > 1 and decoder != "mlp":
            raise ValueError("rec_heads > 1 needs the 'mlp' decoder")
        self.rec_heads = rec_heads
        # extra per-fold decoders (the first fold keeps self.dec, so parameter names stay as before)
        self.dec_extra = nn.ModuleList(
            [nn.Sequential(nn.Linear(D, hid), nn.GELU(), nn.Linear(hid, out_pix)) for _ in range(rec_heads - 1)]
        )
        if head_mode == "global":
            self.loc = nn.Sequential(nn.Linear(zdim, hid), nn.GELU(), nn.Linear(hid, self.P))
            self.par = nn.ModuleDict(
                {
                    f: nn.Sequential(nn.Linear(zdim, hid), nn.GELU(), nn.Linear(hid, self.P * k))
                    for f, k in self.fold_classes.items()
                }
            )
        elif head_mode == "token":
            self.loc = nn.Linear(D, 1)
            self.par = nn.ModuleDict({f: nn.Linear(D, k) for f, k in self.fold_classes.items()})
        else:
            raise ValueError(f"unknown head_mode {head_mode!r}")
        for name, mod in self.named_children():
            if name != "enc":
                mod.apply(_init)

    def _decode(self, tokens, tapped):
        if self.decoder == "mlp":
            return self.dec(tokens)
        if self.decoder == "skip":
            return self.dec(self.dec_norm(torch.cat(tapped, dim=-1)))
        t = self.dec_embed(tokens) + self.dec_pos
        for blk in self.dec_blocks:
            t = blk(t)
        return self.dec(self.dec_norm(t))

    def _to_image(self, out: torch.Tensor) -> torch.Tensor:
        B = out.shape[0]
        g, ps, C = self.enc.grid, self.enc.patch, self.enc.in_ch
        return out.view(B, g, g, C, ps, ps).permute(0, 3, 1, 4, 2, 5).reshape(B, C, g * ps, g * ps)

    def forward(self, x: torch.Tensor) -> dict:
        tokens, z, tapped = self.enc(x, return_taps=True)
        B, N, D = tokens.shape
        g = self.enc.grid
        rec = self._to_image(self._decode(tokens, tapped))
        extra = {}
        if self.rec_heads > 1:
            extra["rec_all"] = [rec] + [self._to_image(d(tokens)) for d in self.dec_extra]
        if self.head_mode == "global":
            loc = self.loc(z)
            par = {f: h(z).view(B, self.P, -1) for f, h in self.par.items()}
        else:
            grid = tokens.transpose(1, 2).reshape(B, D, g, g)
            cells = F.adaptive_avg_pool2d(grid, self.n_grid).flatten(2).transpose(1, 2)  # (B, P, D)
            loc = self.loc(cells).squeeze(-1)
            par = {f: h(cells) for f, h in self.par.items()}
        return {"rec": rec, "loc": loc, "par": par, **extra}
