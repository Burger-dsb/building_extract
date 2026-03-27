import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import sys
from segment_anything import sam_model_registry
from peft import LoraConfig, get_peft_model
try:
    from config import FP16
except ModuleNotFoundError:
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import FP16


class SAMLoRA(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, sam_ckpt=None):
        super().__init__()
        # 1. 加载 SAM ViT-B 模型（不启用4-bit量化，Windows更稳定）
        self.sam = sam_model_registry["vit_b"](checkpoint=sam_ckpt)
        self.num_classes = num_classes
        self.img_size = 512

        # 2. 冻结 SAM 主干（仅训练 LoRA 和分类头）
        for name, param in self.sam.named_parameters():
            param.requires_grad = False

        # 3. LoRA 配置（关键：修正 target_modules 为 SAM 实际参数名）
        lora_config = LoraConfig(
            r=16,  # 秩（越小显存占用越少）
            lora_alpha=32,  # 缩放因子
            target_modules=["qkv", "proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="SEMANTIC_SEGMENTATION"
        )

        # 4. 仅对 Image Encoder 应用 LoRA
        self.sam.image_encoder = get_peft_model(self.sam.image_encoder, lora_config)
        self.sam.image_encoder.print_trainable_parameters()  # 打印可训练参数（约0.5%）

        # 5. 轻量分类头
        self.mask_head = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, kernel_size=1)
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

        # 2. 默认 Box Prompt（覆盖SAM输入尺度整图）
        sam_h, sam_w = sam_x.shape[-2], sam_x.shape[-1]
        box_torch = torch.tensor([[0, 0, sam_w, sam_h]] * B, dtype=torch.float32, device=x.device)

        # 3. Prompt Encoder
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None, boxes=box_torch, masks=None
        )

        # 4. Mask Decoder
        low_res_masks, _ = self.sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )  # [B,1,256,256]

        # 5. 上采样+分类头
        low_res_masks = F.interpolate(low_res_masks, size=(H, W), mode='bilinear', align_corners=False)
        out = self.mask_head(low_res_masks)
        return out  # [B,1,512,512]

    # SAM-LoRA 专用优化器（取消 8-bit，Windows 兼容）
    def get_optimizer(self, lr=1e-4):
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
