import os
import torch
import warnings

warnings.filterwarnings('ignore')
from tqdm import tqdm
from config import *
from dataset import SegFVG, get_loader
from models import build_model
from utils import iou_score


def resolve_prompt_text(default_prompt):
    if isinstance(default_prompt, str):
        if "|" in default_prompt:
            candidates = [p.strip() for p in default_prompt.split("|") if p.strip()]
            return candidates[0] if candidates else "建筑物"
        return default_prompt
    if isinstance(default_prompt, (list, tuple)):
        candidates = [str(p).strip() for p in default_prompt if str(p).strip()]
        return candidates[0] if candidates else "建筑物"
    return str(default_prompt)


# from config import SAM_CKPT, DEVICE
# from models import build_model
#
# # 构建模型
# model = build_model('sam_lora_ovp', sam_ckpt=SAM_CKPT).to(DEVICE)
# # 测试不同文本提示
# text1 = model.encode_text_prompt("建筑物")
# text2 = model.encode_text_prompt("房屋")
# print(f"文本编码形状：{text1.shape}")  # torch.Size([1, 256])
# print(f"不同文本相似度：{F.cosine_similarity(text1, text2).item():.4f}")  # 越接近1越相似
# x = torch.randn(1, 3, 512, 512).to(DEVICE)
# out1 = model(x, prompt_text="建筑物")
# out2 = model(x, prompt_text="道路")  # 非目标文本，提取结果应接近0
# print(f"输出形状：{out1.shape}")  # torch.Size([1, 1, 512, 512])
# print(f"建筑物提示输出均值：{out1.mean().item():.4f}")
# print(f"道路提示输出均值：{out2.mean().item():.4f}")

# ========== 初始化 ==========
assert os.path.exists(SAVE_DIR), f"模型保存目录不存在：{SAVE_DIR}"
os.makedirs(LOG_DIR, exist_ok=True)
model_ckpt = os.path.join(SAVE_DIR, f"{MODEL}_best.pth")
assert os.path.exists(model_ckpt), f"未找到{MODEL}最优模型：{model_ckpt}"

# ========== 数据加载 ==========
print(f"加载测试集：{DATA_ROOT}")
# 原代码
# test_ds = WHUBuilding(DATA_ROOT, 'test', IMG_SIZE)

# 改为
test_ds = SegFVG(DATA_ROOT, 'test', IMG_SIZE)
test_loader = get_loader(test_ds, BATCH_SIZE, NUM_WORKERS, shuffle=False)
print(f"测试集数量：{len(test_ds)}")

# ========== 模型加载 ==========
print(f"加载模型：{MODEL}")
model = build_model(MODEL, IN_CHANNELS, NUM_CLASSES, sam_ckpt=SAM_CKPT).to(DEVICE)
checkpoint = torch.load(model_ckpt, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"模型加载完成，最优Val mIoU: {checkpoint['best_miou']:.4f}")

# ========== 测试 ==========
test_iou = 0.0
test_loss = 0.0
criterion = torch.nn.BCEWithLogitsLoss().to(DEVICE)

print(f"开始测试（设备：{DEVICE}）")
with torch.no_grad():
    pbar = tqdm(test_loader, desc="Testing")
    for imgs, labels in pbar:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # 前向传播
        with torch.cuda.amp.autocast(enabled=FP16):
            if MODEL == 'sam_lora_ovp':
                preds = model(imgs, prompt_text=resolve_prompt_text(PROMPT_TEXT))
            else:
                preds = model(imgs)
            loss = criterion(preds, labels)

        # 计算指标
        test_loss += loss.item()
        batch_iou = iou_score(preds, labels).mean().item()
        test_iou += batch_iou

        pbar.set_postfix({
            'Loss': f"{test_loss / (len(test_loader)):.4f}",
            'IoU': f"{test_iou / (len(test_loader)):.4f}"
        })

# ========== 结果输出 ==========
avg_test_loss = test_loss / len(test_loader)
avg_test_iou = test_iou / len(test_loader)

print("\n========== 测试结果 ==========")
print(f"模型：{MODEL}")
print(f"测试集平均Loss：{avg_test_loss:.4f}")
print(f"测试集mIoU：{avg_test_iou:.4f}")
print("==============================")

# 保存测试结果
with open(os.path.join(LOG_DIR, f"{MODEL}_test_result.txt"), 'w') as f:
    f.write(f"Model: {MODEL}\n")
    f.write(f"Test Loss: {avg_test_loss:.4f}\n")
    f.write(f"Test mIoU: {avg_test_iou:.4f}\n")
    f.write(f"Best Val mIoU: {checkpoint['best_miou']:.4f}\n")
print(f"测试结果已保存至：{os.path.join(LOG_DIR, f'{MODEL}_test_result.txt')}")
