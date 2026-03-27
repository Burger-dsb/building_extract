import torch
import torch.nn as nn
import torch.nn.functional as F
from config import FP16


class SegEarthOV3FT(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, sam_ckpt="sam3_vit_large.pth"):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels

        from segment_geospatial import sam_model_registry
        self.sam = sam_model_registry["sam3_vit_l"](checkpoint=sam_ckpt)

        for param in self.sam.parameters():
            param.requires_grad = False

        self.encoder_adapter = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.1)
        )

        self.scale_fusion = nn.Sequential(
            nn.Conv2d(768, 256, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    @torch.cuda.amp.autocast(enabled=FP16)
    def forward(self, x):
        B, C, H, W = x.shape

        with torch.no_grad():
            features = self.sam.image_encoder(x)

        if isinstance(features, (list, tuple)):
            enhanced_feat = []
            for feat in features:
                feat_up = F.interpolate(feat, size=features[0].shape[2:], mode="bilinear", align_corners=False)
                feat_adapted = self.encoder_adapter(feat_up)
                enhanced_feat.append(feat_adapted)
            feat_fused = torch.cat(enhanced_feat, dim=1)
        else:
            feat_fused = self.encoder_adapter(features)

        output = self.scale_fusion(feat_fused)
        output = F.interpolate(output, size=(H, W), mode="bilinear", align_corners=False)

        return output

    def get_optimizer(self, lr=1e-4):
        trainable_params = []
        for name, param in self.named_parameters():
            if "encoder_adapter" in name or "scale_fusion" in name:
                trainable_params.append(param)
        return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)