import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
import math
try:
    from config import FP16
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import FP16


# -------------------------- 轻量注意力模块 --------------------------
class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.reshape(B, N, self.heads, -1).transpose(1, 2), qkv)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        out = self.to_out(out)
        return out


# -------------------------- MLP 模块 --------------------------
class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, dropout=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# -------------------------- Transformer 块 --------------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, dim_head, mlp_ratio=4., dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, hidden_features=int(dim * mlp_ratio), dropout=dropout)

    def forward(self, x):
        if x.dim() == 4:
            b, c, h, w = x.shape
            max_tokens = 4096
            sr = 1
            if h * w > max_tokens:
                sr = int(math.ceil(math.sqrt((h * w) / max_tokens)))
            if sr > 1:
                x_small = F.avg_pool2d(x, kernel_size=sr, stride=sr)
            else:
                x_small = x
            hs, ws = x_small.shape[2], x_small.shape[3]

            attn_tokens = x_small.flatten(2).transpose(1, 2)
            attn_tokens = attn_tokens + self.attn(self.norm1(attn_tokens))
            attn_out = attn_tokens.transpose(1, 2).reshape(b, c, hs, ws)
            if hs != h or ws != w:
                attn_out = F.interpolate(attn_out, size=(h, w), mode='bilinear', align_corners=False)
            x = x + attn_out

            mlp_tokens = x_small.flatten(2).transpose(1, 2)
            mlp_tokens = mlp_tokens + self.mlp(self.norm2(mlp_tokens))
            mlp_out = mlp_tokens.transpose(1, 2).reshape(b, c, hs, ws)
            if hs != h or ws != w:
                mlp_out = F.interpolate(mlp_out, size=(h, w), mode='bilinear', align_corners=False)
            x = x + mlp_out
            return x
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# -------------------------- 编码器 --------------------------
class Encoder(nn.Module):
    def __init__(self, in_channels=3, dims=[32, 64, 128, 256], depths=[2, 2, 2, 2]):
        super().__init__()
        # 卷积嵌入层（替代PatchEmbed）
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dims[0]),
            nn.ReLU()
        )

        self.stages = nn.ModuleList()
        for i in range(len(dims)):
            # 下采样 + Transformer块
            stage = nn.Sequential(
                nn.Conv2d(dims[i - 1] if i > 0 else dims[0], dims[i], kernel_size=3, stride=2,
                          padding=1) if i > 0 else nn.Identity(),
                *[TransformerBlock(dims[i], heads=8, dim_head=32) for _ in range(depths[i])]
            )
            self.stages.append(stage)

    def forward(self, x):
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


# -------------------------- 解码器 --------------------------
class Decoder(nn.Module):
    def __init__(self, dims=[32, 64, 128, 256], num_classes=1):
        super().__init__()
        # 特征融合
        self.fuse1 = nn.Conv2d(dims[3], dims[2], kernel_size=1)
        self.fuse2 = nn.Conv2d(dims[2], dims[1], kernel_size=1)
        self.fuse3 = nn.Conv2d(dims[1], dims[0], kernel_size=1)

        # 最终分类头
        self.head = nn.Sequential(
            nn.Conv2d(dims[0], dims[0], kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dims[0], num_classes, kernel_size=1)
        )

    def forward(self, features):
        f1, f2, f3, f4 = features  # 4个尺度的特征

        # 上采样+融合
        x = F.interpolate(self.fuse1(f4), size=f3.shape[2:], mode='bilinear', align_corners=False) + f3
        x = F.interpolate(self.fuse2(x), size=f2.shape[2:], mode='bilinear', align_corners=False) + f2
        x = F.interpolate(self.fuse3(x), size=f1.shape[2:], mode='bilinear', align_corners=False) + f1

        # 上采样到原图尺寸
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.head(x)
        return out


# -------------------------- SegFormer 主模型 --------------------------
class SegFormer(nn.Module):
    """SegFormer-B0 轻量版（遥感建筑物提取专用）"""

    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()
        self.encoder = Encoder(in_channels=in_channels, dims=[32, 64, 128, 256], depths=[1, 1, 1, 1])  # 简化深度，省显存
        self.decoder = Decoder(dims=[32, 64, 128, 256], num_classes=num_classes)

    @torch.cuda.amp.autocast(enabled=FP16)
    def forward(self, x):
        features = self.encoder(x)
        out = self.decoder(features)
        return out  # [B, num_classes, H, W]
