import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Глобал тохиргоо (notebook-ийн config-той ижил) ──────────────────────────
IMG_SIZE    = 256
NUM_CLASSES = 3
BASE_CH     = 32


# ===========================================================================
#  UNet — суурь архитектур
# ===========================================================================
class DoubleConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = DoubleConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        skip = self.conv(x)
        return skip, self.pool(skip)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.upconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv   = DoubleConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.upconv(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear',
                              align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=NUM_CLASSES):
        super().__init__()
        self.enc1 = EncoderBlock(in_ch, 32)
        self.enc2 = EncoderBlock(32,    64)
        self.enc3 = EncoderBlock(64,   128)
        self.enc4 = EncoderBlock(128,  256)
        self.bn   = DoubleConvBlock(256, 512)
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128,  64,  64)
        self.dec1 = DecoderBlock( 64,  32,  32)
        self.head = nn.Conv2d(32, out_ch, 1)

    def forward(self, x):
        s1, x = self.enc1(x); s2, x = self.enc2(x)
        s3, x = self.enc3(x); s4, x = self.enc4(x)
        x = self.bn(x)
        x = self.dec4(x, s4); x = self.dec3(x, s3)
        x = self.dec2(x, s2); x = self.dec1(x, s1)
        return self.head(x)


# ===========================================================================
#  TransUNet — Transformer bottleneck-тэй
# ===========================================================================
class TransformerBottleneck(nn.Module):
    def __init__(self, channels, num_heads=4, num_layers=2, patch_size=2,
                 dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        inner_ch = channels * patch_size * patch_size

        self.patch_embed = nn.Conv2d(channels, inner_ch, kernel_size=patch_size,
                                     stride=patch_size)
        self.norm_pre    = nn.LayerNorm(inner_ch)
        self.layers      = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=inner_ch, nhead=num_heads,
                dim_feedforward=inner_ch * 4,
                dropout=dropout, batch_first=True, norm_first=True
            )
            for _ in range(num_layers)
        ])
        self.norm_post = nn.LayerNorm(inner_ch)
        self.proj_back = nn.Conv2d(inner_ch, channels, kernel_size=1)
        self.upsample  = nn.Upsample(scale_factor=patch_size, mode='bilinear',
                                     align_corners=False)

    def forward(self, x):
        B, C, H, W = x.shape
        z = self.patch_embed(x)
        _, C2, H2, W2 = z.shape

        tokens = z.flatten(2).transpose(1, 2)
        tokens = self.norm_pre(tokens)
        for layer in self.layers:
            tokens = layer(tokens)
        tokens = self.norm_post(tokens)

        z = tokens.transpose(1, 2).reshape(B, C2, H2, W2)
        return x + self.upsample(self.proj_back(z))


class TransUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=NUM_CLASSES, base_ch=BASE_CH,
                 num_heads=8, num_layers=4, dropout=0.1):
        super().__init__()
        b = base_ch

        self.enc1 = EncoderBlock(in_ch, b)
        self.enc2 = EncoderBlock(b,   b*2)
        self.enc3 = EncoderBlock(b*2, b*4)
        self.enc4 = EncoderBlock(b*4, b*8)

        self.bottleneck = TransformerBottleneck(
            channels=b*8, num_heads=num_heads, num_layers=num_layers,
            dropout=dropout
        )

        self.dec4 = DecoderBlock(b*8, b*8, b*4)
        self.dec3 = DecoderBlock(b*4, b*4, b*2)
        self.dec2 = DecoderBlock(b*2, b*2, b)
        self.dec1 = DecoderBlock(b,   b,   b//2)
        self.head = nn.Conv2d(b//2, out_ch, 1)

    def forward(self, x):
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.head(x)


# ===========================================================================
#  DiffusionTransUNet — diffusion-style DiT bottleneck-тэй
# ===========================================================================
class TimestepEmbedding(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    @staticmethod
    def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
        half  = dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None, :]
        return torch.cat([args.sin(), args.cos()], dim=-1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.sinusoidal(t, self.embed_dim))


class AdaLNZero(nn.Module):
    def __init__(self, embed_dim: int, cond_dim: int):
        super().__init__()
        self.silu   = nn.SiLU()
        self.linear = nn.Linear(cond_dim, 6 * embed_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, cond: torch.Tensor):
        return self.linear(self.silu(cond)).chunk(6, dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, cond_dim: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.adaLN = AdaLNZero(d_model, cond_dim)
        self.attn  = nn.MultiheadAttention(d_model, num_heads, dropout=dropout,
                                           batch_first=True)
        ffn_dim    = int(d_model * mlp_ratio)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2 = self.adaLN(cond)
        xn = self.norm1(x) * (1 + sc1.unsqueeze(1)) + s1.unsqueeze(1)
        x  = x + g1.unsqueeze(1) * self.attn(xn, xn, xn)[0]
        xn = self.norm2(x) * (1 + sc2.unsqueeze(1)) + s2.unsqueeze(1)
        x  = x + g2.unsqueeze(1) * self.ffn(xn)
        return x


class DiffusionTransformerBottleneck(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8, num_layers: int = 4,
                 patch_size: int = 2, dropout: float = 0.1, T: int = 1000):
        super().__init__()
        self.patch_size = patch_size
        self.T          = T
        D               = channels * patch_size * patch_size

        self.patch_embed = nn.Conv2d(channels, D, kernel_size=patch_size,
                                     stride=patch_size)
        self.proj_back   = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        self.upsample    = nn.Upsample(scale_factor=patch_size, mode='bilinear',
                                       align_corners=False)
        self.out_proj    = nn.Conv2d(D, channels, kernel_size=1)
        self.t_embed     = TimestepEmbedding(D)
        self.blocks      = nn.ModuleList([
            DiTBlock(D, num_heads, cond_dim=D, mlp_ratio=4.0, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.max_tokens = 512
        self.pos_embed  = nn.Parameter(torch.zeros(1, self.max_tokens, D))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _add_noise(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        alpha_bar = (1.0 - t.float() / self.T).clamp(0.05, 1.0)
        s  = alpha_bar.sqrt()[:, None, None]
        ns = (1 - alpha_bar).sqrt()[:, None, None]
        return s * x + ns * torch.randn_like(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t = torch.randint(1, self.T + 1, (B,), device=x.device)

        z = self.patch_embed(x)
        _, D, H2, W2 = z.shape
        N = H2 * W2

        tokens = z.flatten(2).transpose(1, 2)
        tokens = self._add_noise(tokens, t)
        tokens = tokens + self.pos_embed[:, :N, :]
        cond   = self.t_embed(t)

        for block in self.blocks:
            tokens = block(tokens, cond)

        tokens = self.proj_back(tokens)
        z = tokens.transpose(1, 2).reshape(B, D, H2, W2)
        return x + self.out_proj(self.upsample(z))


class DiffusionTransUNet(nn.Module):
    def __init__(self, in_ch: int = 1, out_ch: int = NUM_CLASSES,
                 base_ch: int = BASE_CH, num_heads: int = 8,
                 num_layers: int = 4, dropout: float = 0.1, T: int = 1000):
        super().__init__()
        b = base_ch

        self.enc1 = EncoderBlock(in_ch, b)
        self.enc2 = EncoderBlock(b,   b*2)
        self.enc3 = EncoderBlock(b*2, b*4)
        self.enc4 = EncoderBlock(b*4, b*8)

        self.bottleneck = DiffusionTransformerBottleneck(
            channels=b*8, num_heads=num_heads, num_layers=num_layers,
            patch_size=2, dropout=dropout, T=T,
        )

        self.dec4 = DecoderBlock(b*8, b*8, b*4)
        self.dec3 = DecoderBlock(b*4, b*4, b*2)
        self.dec2 = DecoderBlock(b*2, b*2, b)
        self.dec1 = DecoderBlock(b,   b,   b//2)
        self.head = nn.Conv2d(b//2, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1, x = self.enc1(x)
        s2, x = self.enc2(x)
        s3, x = self.enc3(x)
        s4, x = self.enc4(x)
        x = self.bottleneck(x)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.head(x)
