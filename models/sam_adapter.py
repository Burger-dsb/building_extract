import torch
import torch.nn as nn
import os
import sys
from segment_anything import sam_model_registry
try:
    from config import FP16
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import FP16
import torch.nn.functional as F


class Adapter(nn.Module):
    """轻量Adapter模块（仅训练少量参数）"""

    def __init__(self, dim, mlp_ratio=0.25):
        super().__init__()
        self.dim = dim
        self.hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return residual + x


class SAMAdapter(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, sam_ckpt=None):
        super().__init__()
        # 加载SAM基础模型（ViT-B，小显存首选）
        self.sam = sam_model_registry["vit_b"](checkpoint=sam_ckpt)
        self.num_classes = num_classes
        self.img_size = 512

        # 冻结SAM主干（仅训练Adapter和分类头）
        for name, param in self.sam.named_parameters():
            param.requires_grad = False

        # 给Image Encoder每层添加Adapter
        for block in self.sam.image_encoder.blocks:
            block.adapter = Adapter(dim=768)
            for param in block.adapter.parameters():
                param.requires_grad = True
            origin_forward = block.forward

            def forward_with_adapter(x, origin_forward=origin_forward, adapter=block.adapter):
                x = origin_forward(x)
                return adapter(x)

            block.forward = forward_with_adapter

        # 替换SAM的Mask Decoder为轻量分类头（适配建筑物提取）
        self.mask_head = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, num_classes, kernel_size=1)
        )

    @torch.cuda.amp.autocast(enabled=FP16)
    def forward(self, x):
        B, C, H, W = x.shape

        sam_input_size = self.sam.image_encoder.img_size
        if H != sam_input_size or W != sam_input_size:
            sam_x = F.interpolate(x, size=(sam_input_size, sam_input_size), mode='bilinear', align_corners=False)
        else:
            sam_x = x
        image_embedding = self.sam.image_encoder(sam_x)

        # Step2: 生成默认Box Prompt（覆盖SAM输入尺度整图）
        sam_h, sam_w = sam_x.shape[-2], sam_x.shape[-1]
        box_torch = torch.tensor([[0, 0, sam_w, sam_h]] * B, dtype=torch.float32, device=x.device)

        # Step3: Prompt Encoder编码
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None,
            boxes=box_torch,
            masks=None,
        )

        # Step4: Mask Decoder生成掩码
        low_res_masks, _ = self.sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )  # [B, 1, 256, 256]

        # Step5: 上采样+分类头（输出[B,1,512,512]）
        low_res_masks = F.interpolate(low_res_masks, size=(H, W), mode='bilinear', align_corners=False)
        out = self.mask_head(low_res_masks)
        return out  # [B, num_classes, H, W]
