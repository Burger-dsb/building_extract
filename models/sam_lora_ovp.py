import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from segment_anything import sam_model_registry
from transformers import CLIPTextModel, CLIPTokenizer
from config import FP16


class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, r=16, alpha=32):
        super().__init__()
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.A = nn.Parameter(torch.randn(in_dim, r))
        self.B = nn.Parameter(torch.zeros(r, out_dim))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        lora_out = (x @ self.A @ self.B) * self.scaling
        return lora_out


class PrototypePromptEncoder(nn.Module):
    def __init__(self, dim=256, prototype_count=6):
        super().__init__()
        self.prototype_count = prototype_count
        self.base_proj = nn.Linear(dim, dim)
        self.token_proj = nn.Linear(dim, dim * prototype_count)
        self.gate_proj = nn.Linear(dim, prototype_count)

    def forward(self, text_embeds):
        base = self.base_proj(text_embeds)
        tokens = self.token_proj(base).view(text_embeds.size(0), self.prototype_count, -1)
        gates = torch.softmax(self.gate_proj(base), dim=-1).unsqueeze(-1)
        tokens = tokens * gates
        global_token = tokens.sum(dim=1, keepdim=True)
        return tokens, global_token


class CrossModalPromptFusion(nn.Module):
    def __init__(self, dim=256, heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, image_tokens, prompt_tokens):
        fused_tokens, _ = self.attn(prompt_tokens, image_tokens, image_tokens)
        out = self.norm1(prompt_tokens + fused_tokens)
        out = self.norm2(out + self.ffn(out))
        return out


class SAMLoRAOVP(nn.Module):
    def __init__(self, in_channels=3, num_classes=1, sam_ckpt=None, prompt_text="建筑物", prototype_count=6):
        super().__init__()
        self.sam = sam_model_registry["vit_b"](checkpoint=sam_ckpt)
        self.num_classes = num_classes
        self.img_size = 512

        for name, param in self.sam.named_parameters():
            param.requires_grad = False

        for block in self.sam.image_encoder.blocks:
            qkv = block.attn.qkv
            in_dim = qkv.in_features
            out_dim = qkv.out_features
            block.attn.qkv = self._replace_qkv_with_lora(qkv, in_dim, out_dim)

        self.clip_tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32")
        for param in self.clip_text_encoder.parameters():
            param.requires_grad = False

        self.text_proj = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 256)
        )
        self.prototype_encoder = PrototypePromptEncoder(dim=256, prototype_count=prototype_count)
        self.prompt_fusion = CrossModalPromptFusion(dim=256, heads=8)

        self.mask_head = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

        self.prompt_text = prompt_text
        self.prototype_count = prototype_count

    def _replace_qkv_with_lora(self, original_qkv, in_dim, out_dim):
        lora = LoRALayer(in_dim, out_dim, r=16, alpha=32)

        class QKVWithLoRA(nn.Module):
            def __init__(self, original, lora):
                super().__init__()
                self.original = original
                self.lora = lora

            def forward(self, x):
                return self.original(x) + self.lora(x)

        return QKVWithLoRA(original_qkv, lora)

    def _normalize_prompts(self, prompt_text=None):
        text = prompt_text if prompt_text is not None else self.prompt_text
        if isinstance(text, str):
            if "|" in text:
                prompts = [p.strip() for p in text.split("|") if p.strip()]
                return prompts if prompts else ["建筑物"]
            return [text]
        if isinstance(text, (list, tuple)):
            prompts = [str(p).strip() for p in text if str(p).strip()]
            return prompts if prompts else ["建筑物"]
        return [str(text)]

    def encode_text_prompt(self, prompt_text=None, device=None):
        if device is None:
            device = next(self.parameters()).device
        prompts = self._normalize_prompts(prompt_text)
        inputs = self.clip_tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True
        ).to(device)
        text_outputs = self.clip_text_encoder(**inputs)
        text_embeds = self.text_proj(text_outputs.pooler_output)
        return text_embeds

    @torch.cuda.amp.autocast(enabled=FP16)
    def forward(self, x, prompt_text=None):
        B, C, H, W = x.shape

        sam_input_size = self.sam.image_encoder.img_size
        if H != sam_input_size or W != sam_input_size:
            sam_x = F.interpolate(x, size=(sam_input_size, sam_input_size), mode='bilinear', align_corners=False)
        else:
            sam_x = x
        image_embedding = self.sam.image_encoder(sam_x)

        text_embeds = self.encode_text_prompt(prompt_text, device=x.device)
        prototype_tokens, global_token = self.prototype_encoder(text_embeds)
        prototype_tokens = prototype_tokens.mean(dim=0, keepdim=True)
        global_token = global_token.mean(dim=0, keepdim=True)
        sparse_embeddings = prototype_tokens.repeat(B, 1, 1)

        b, c, h, w = image_embedding.shape
        image_tokens = image_embedding.flatten(2).transpose(1, 2)
        fused_sparse = self.prompt_fusion(image_tokens, sparse_embeddings)
        sparse_embeddings = sparse_embeddings + fused_sparse

        global_token_expanded = global_token.repeat(B, 1, 1)
        dense_scores = torch.bmm(image_tokens, global_token_expanded.transpose(1, 2))
        dense_scores = torch.softmax(dense_scores, dim=1)
        dense_tokens = image_tokens * dense_scores
        dense_embeddings = dense_tokens.transpose(1, 2).reshape(b, c, h, w)

        image_pe = self.sam.prompt_encoder.get_dense_pe()
        dense_embeddings = F.interpolate(
            dense_embeddings,
            size=image_pe.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        low_res_masks, _ = self.sam.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        low_res_masks = F.interpolate(low_res_masks, size=(H, W), mode='bilinear', align_corners=False)
        out = self.mask_head(low_res_masks)
        return out

    def get_optimizer(self, lr=1e-4):
        trainable_params = []
        for name, param in self.named_parameters():
            if (
                "lora" in name
                or "text_proj" in name
                or "prototype_encoder" in name
                or "prompt_fusion" in name
                or "mask_head" in name
            ):
                trainable_params.append(param)
        return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
