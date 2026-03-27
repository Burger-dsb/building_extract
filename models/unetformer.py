import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from config import FP16


class TransformerBlock(nn.Module):
    """轻量Transformer块（适配遥感影像）"""

    def __init__(self, dim, heads=4, dim_head=64, mlp_ratio=2.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        self.inner_dim = dim_head * heads

        # 多头注意力
        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)
        self.proj = nn.Linear(self.inner_dim, dim)

        # MLP
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        # 维度转换：[B,C,H,W] -> [B,H*W,C]
        x = rearrange(x, 'b c h w -> b (h w) c')

        # 多头注意力
        residual = x
        x = self.norm1(x)
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, H * W, self.inner_dim)
        x = self.proj(x)
        x += residual

        # MLP
        residual = x
        x = self.norm2(x)
        x = self.mlp(x)
        x += residual

        # 维度还原：[B,H*W,C] -> [B,C,H,W]
        x = rearrange(x, 'b (h w) c -> b c h w', h=H, w=W)
        return x


class Encoder(nn.Module):
    """UnetFormer编码器"""

    def __init__(self, in_channels, dims=[64, 128, 256], depths=[2, 2, 2]):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, dims[0], kernel_size=3, padding=1)

        self.stages = nn.ModuleList()
        for i in range(len(dims)):
            stage = nn.Sequential(
                *[TransformerBlock(dims[i]) for _ in range(depths[i])],
                nn.MaxPool2d(2) if i < len(dims) - 1 else nn.Identity()
            )
            self.stages.append(stage)

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class Decoder(nn.Module):
    """UnetFormer解码器"""

    def __init__(self, dims=[64, 128, 256], num_classes=1):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(dims[2], dims[1], kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(dims[1], dims[0], kernel_size=2, stride=2)

        self.conv1 = nn.Conv2d(dims[1] * 2, dims[1], kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(dims[0] * 2, dims[0], kernel_size=3, padding=1)

        self.final_conv = nn.Conv2d(dims[0], num_classes, kernel_size=1)

    def forward(self, features):
        f1, f2, f3 = features  # [B,64,256,256], [B,128,128,128], [B,256,64,64]

        # 上采样+融合
        x = self.up1(f3)  # [B,128,128,128]
        x = torch.cat([x, f2], dim=1)  # [B,256,128,128]
        x = self.conv1(x)  # [B,128,128,128]

        x = self.up2(x)  # [B,64,256,256]
        x = torch.cat([x, f1], dim=1)  # [B,128,256,256]
        x = self.conv2(x)  # [B,64,256,256]

        # 上采样到原图尺寸+输出
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)  # [B,64,512,512]
        out = self.final_conv(x)
        return out


class UnetFormer(nn.Module):
    """UnetFormer（遥感建筑物提取轻量版）"""

    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.encoder = Encoder(in_channels, dims=[64, 128, 256], depths=[1, 1, 1])  # 简化深度，省显存
        self.decoder = Decoder(dims=[64, 128, 256], num_classes=num_classes)

    @torch.cuda.amp.autocast(enabled=FP16)
    def forward(self, x):
        features = self.encoder(x)
        out = self.decoder(features)
        return out  # [B,1,512,512]