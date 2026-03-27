import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import random
import time
import torch
import warnings
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
from tqdm import tqdm
from config import *
from dataset import SegFVG, get_loader
from models import build_model
from utils import DiceBCELoss, DiceBCEBoundaryLoss, iou_score, dice_score, precision_score, recall_score, f1_score, get_scaler


def sample_prompt_text(default_prompt, stochastic=True):
    if isinstance(default_prompt, str):
        if "|" in default_prompt:
            candidates = [p.strip() for p in default_prompt.split("|") if p.strip()]
            if not candidates:
                return "建筑物"
            return random.choice(candidates) if stochastic else candidates[0]
        return default_prompt
    if isinstance(default_prompt, (list, tuple)):
        candidates = [str(p).strip() for p in default_prompt if str(p).strip()]
        if not candidates:
            return "建筑物"
        return random.choice(candidates) if stochastic else candidates[0]
    return str(default_prompt)

# ========== 初始化 ==========
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs('curves', exist_ok=True)

curves_name = f"{MODEL}_lr{LR}_bs{BATCH_SIZE}_ep{EPOCHS}"
csv_path = os.path.join('curves', f'{curves_name}_log.csv')
plot_loss = os.path.join('curves', f'{curves_name}_loss.png')
plot_iou = os.path.join('curves', f'{curves_name}_iou.png')
plot_dice = os.path.join('curves', f'{curves_name}_dice.png')
plot_precision = os.path.join('curves', f'{curves_name}_precision.png')
plot_recall = os.path.join('curves', f'{curves_name}_recall.png')
plot_f1 = os.path.join('curves', f'{curves_name}_f1.png')

with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Epoch', 'Train_Loss', 'Train_IoU', 'Train_Dice', 'Train_Precision', 'Train_Recall', 'Train_F1',
                     'Val_Loss', 'Val_IoU', 'Val_Dice', 'Val_Precision', 'Val_Recall', 'Val_F1'])

history = {'train_loss': [], 'train_iou': [], 'train_dice': [], 'train_precision': [], 'train_recall': [], 'train_f1': [],
           'val_loss': [], 'val_iou': [], 'val_dice': [], 'val_precision': [], 'val_recall': [], 'val_f1': []}

# ========== 数据加载 ==========
print(f"加载数据集：{DATA_ROOT}")
# 原代码
# train_ds = WHUBuilding(DATA_ROOT, 'train', IMG_SIZE)
# val_ds = WHUBuilding(DATA_ROOT, 'val', IMG_SIZE)

# 改为
train_ds = SegFVG(DATA_ROOT, 'train', IMG_SIZE)
val_ds = SegFVG(DATA_ROOT, 'val', IMG_SIZE)
train_loader = get_loader(train_ds, BATCH_SIZE, NUM_WORKERS)
val_loader = get_loader(val_ds, BATCH_SIZE, NUM_WORKERS, shuffle=False)
print(f"训练集数量：{len(train_ds)} | 验证集数量：{len(val_ds)}")

# ========== 模型加载 ==========
print(f"加载模型：{MODEL}")
model = build_model(MODEL, IN_CHANNELS, NUM_CLASSES, sam_ckpt=SAM_CKPT).to(DEVICE)

# ========== 优化器配置 ==========
if MODEL in {'sam_lora', 'sam_lora_ovp'}:
    optimizer = model.get_optimizer(lr=LR)
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

# ========== 学习率调度器 ==========
if SCHEDULER == 'plateau':
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=SCHEDULER_PATIENCE, factor=SCHEDULER_FACTOR, verbose=True
    )
elif SCHEDULER == 'cosine':
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR * 0.01)
else:
    scheduler = None

# Warmup
if WARMUP_EPOCHS > 0:
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS
    )
else:
    warmup_scheduler = None

# ========== 损失函数+混合精度 ==========
if MODEL == 'sam_lora_ovp':
    criterion = DiceBCEBoundaryLoss().to(DEVICE)
else:
    criterion = DiceBCELoss().to(DEVICE)
scaler = get_scaler()  # 混合精度缩放器
best_miou = 0.0  # 最优验证集mIoU
early_stop_counter = 0  # 早停计数器

# ========== 训练主循环 ==========
print(f"开始训练（{EPOCHS}轮），设备：{DEVICE}")
train_start_time = time.time()
for epoch in range(EPOCHS):
    epoch_start_time = time.time()
    # ---------- 训练阶段 ----------
    model.train()
    train_loss = 0.0
    train_iou = 0.0
    train_dice = 0.0
    train_precision = 0.0
    train_recall = 0.0
    train_f1 = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")

    optimizer.zero_grad()
    for batch_idx, (imgs, labels) in enumerate(pbar):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        # 混合精度前向传播
        with torch.cuda.amp.autocast(enabled=FP16):
            if MODEL == 'sam_lora_ovp':
                prompt_text = sample_prompt_text(PROMPT_TEXT, stochastic=True)
                preds = model(imgs, prompt_text=prompt_text)
            else:
                preds = model(imgs)
            loss = criterion(preds, labels)
            loss = loss / ACCUM_STEPS  # 梯度累积，损失均分

        # 反向传播
        if scaler:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # 梯度裁剪
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)

        # 梯度累积更新
        if (batch_idx + 1) % ACCUM_STEPS == 0:
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        # 计算指标
        train_loss += loss.item() * ACCUM_STEPS
        train_iou += iou_score(preds, labels).mean().item()
        train_dice += dice_score(preds, labels).mean().item()
        train_precision += precision_score(preds, labels).mean().item()
        train_recall += recall_score(preds, labels).mean().item()
        train_f1 += f1_score(preds, labels).mean().item()

        # 进度条更新
        pbar.set_postfix({
            'Loss': f"{train_loss / (batch_idx + 1):.4f}",
            'IoU': f"{train_iou / (batch_idx + 1):.4f}"
        })

    if len(train_loader) % ACCUM_STEPS != 0:
        if scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

    # ---------- 验证阶段 ----------
    model.eval()
    val_loss = 0.0
    val_iou = 0.0
    val_dice = 0.0
    val_precision = 0.0
    val_recall = 0.0
    val_f1 = 0.0
    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]")
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            with torch.cuda.amp.autocast(enabled=FP16):
                if MODEL == 'sam_lora_ovp':
                    prompt_text = sample_prompt_text(PROMPT_TEXT, stochastic=False)
                    preds = model(imgs, prompt_text=prompt_text)
                else:
                    preds = model(imgs)
                loss = criterion(preds, labels)

            val_loss += loss.item()
            val_iou += iou_score(preds, labels).mean().item()
            val_dice += dice_score(preds, labels).mean().item()
            val_precision += precision_score(preds, labels).mean().item()
            val_recall += recall_score(preds, labels).mean().item()
            val_f1 += f1_score(preds, labels).mean().item()

            pbar.set_postfix({
                'Loss': f"{val_loss / (len(val_loader)):.4f}",
                'IoU': f"{val_iou / (len(val_loader)):.4f}"
            })

    # 计算平均指标
    avg_train_loss = train_loss / len(train_loader)
    avg_train_iou = train_iou / len(train_loader)
    avg_train_dice = train_dice / len(train_loader)
    avg_train_precision = train_precision / len(train_loader)
    avg_train_recall = train_recall / len(train_loader)
    avg_train_f1 = train_f1 / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    avg_val_iou = val_iou / len(val_loader)
    avg_val_dice = val_dice / len(val_loader)
    avg_val_precision = val_precision / len(val_loader)
    avg_val_recall = val_recall / len(val_loader)
    avg_val_f1 = val_f1 / len(val_loader)

    # 学习率调度
    if scheduler is not None:
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(avg_val_iou)
        else:
            scheduler.step()
    if warmup_scheduler is not None and epoch < WARMUP_EPOCHS:
        warmup_scheduler.step()

    # 保存最优模型
    if avg_val_iou > best_miou:
        best_miou = avg_val_iou
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_miou': best_miou,
        }, os.path.join(SAVE_DIR, f"{MODEL}_best.pth"))
        print(f"保存最优模型！Val mIoU: {best_miou:.4f}")

    # 打印日志
    print(f"\nEpoch {epoch + 1} Summary:")
    print(f"Train Loss: {avg_train_loss:.4f} | Train IoU: {avg_train_iou:.4f} | Train Dice: {avg_train_dice:.4f}")
    print(f"Val Loss: {avg_val_loss:.4f} | Val IoU: {avg_val_iou:.4f} | Val Dice: {avg_val_dice:.4f}")
    print(f"Train F1: {avg_train_f1:.4f} | Val F1: {avg_val_f1:.4f}")
    print(f"Best Val IoU: {best_miou:.4f} | Current LR: {optimizer.param_groups[0]['lr']:.2e}\n")

    # 早停检查
    if EARLY_STOP_PATIENTE > 0:
        if avg_val_iou > best_miou:
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= EARLY_STOP_PATIENTE:
                print(f"早停触发！连续{EARLY_STOP_PATIENTE}轮未提升。")
                break

    epoch_time = time.time() - epoch_start_time
    print(f"Epoch {epoch + 1} 用时：{epoch_time:.1f}s")

    with open(csv_path, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch + 1, f"{avg_train_loss:.6f}", f"{avg_train_iou:.6f}",
                         f"{avg_train_dice:.6f}", f"{avg_train_precision:.6f}", f"{avg_train_recall:.6f}", f"{avg_train_f1:.6f}",
                         f"{avg_val_loss:.6f}", f"{avg_val_iou:.6f}",
                         f"{avg_val_dice:.6f}", f"{avg_val_precision:.6f}", f"{avg_val_recall:.6f}", f"{avg_val_f1:.6f}"])

    history['train_loss'].append(avg_train_loss)
    history['train_iou'].append(avg_train_iou)
    history['train_dice'].append(avg_train_dice)
    history['train_precision'].append(avg_train_precision)
    history['train_recall'].append(avg_train_recall)
    history['train_f1'].append(avg_train_f1)
    history['val_loss'].append(avg_val_loss)
    history['val_iou'].append(avg_val_iou)
    history['val_dice'].append(avg_val_dice)
    history['val_precision'].append(avg_val_precision)
    history['val_recall'].append(avg_val_recall)
    history['val_f1'].append(avg_val_f1)

print(f"训练完成！最优Val mIoU: {best_miou:.4f}，模型保存至：{SAVE_DIR}")

total_time = time.time() - train_start_time
hours = int(total_time // 3600)
minutes = int((total_time % 3600) // 60)
seconds = int(total_time % 60)
print(f"总训练时间：{hours}h {minutes}m {seconds}s")

epochs_range = range(1, len(history['train_loss']) + 1)

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_loss'], 'b-', label='Train Loss')
plt.plot(epochs_range, history['val_loss'], 'r-', label='Val Loss')
plt.title(f'{MODEL} Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig(plot_loss, dpi=150, bbox_inches='tight')
plt.close()
print(f"Loss曲线已保存：{plot_loss}")

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_iou'], 'b-', label='Train IoU')
plt.plot(epochs_range, history['val_iou'], 'r-', label='Val IoU')
plt.title(f'{MODEL} IoU Curve')
plt.xlabel('Epoch')
plt.ylabel('IoU')
plt.legend()
plt.grid(True)
plt.savefig(plot_iou, dpi=150, bbox_inches='tight')
plt.close()
print(f"IoU曲线已保存：{plot_iou}")

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_dice'], 'b-', label='Train Dice')
plt.plot(epochs_range, history['val_dice'], 'r-', label='Val Dice')
plt.title(f'{MODEL} Dice Curve')
plt.xlabel('Epoch')
plt.ylabel('Dice')
plt.legend()
plt.grid(True)
plt.savefig(plot_dice, dpi=150, bbox_inches='tight')
plt.close()
print(f"Dice曲线已保存：{plot_dice}")

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_precision'], 'b-', label='Train Precision')
plt.plot(epochs_range, history['val_precision'], 'r-', label='Val Precision')
plt.title(f'{MODEL} Precision Curve')
plt.xlabel('Epoch')
plt.ylabel('Precision')
plt.legend()
plt.grid(True)
plt.savefig(plot_precision, dpi=150, bbox_inches='tight')
plt.close()
print(f"Precision曲线已保存：{plot_precision}")

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_recall'], 'b-', label='Train Recall')
plt.plot(epochs_range, history['val_recall'], 'r-', label='Val Recall')
plt.title(f'{MODEL} Recall Curve')
plt.xlabel('Epoch')
plt.ylabel('Recall')
plt.legend()
plt.grid(True)
plt.savefig(plot_recall, dpi=150, bbox_inches='tight')
plt.close()
print(f"Recall曲线已保存：{plot_recall}")

plt.figure(figsize=(10, 5))
plt.plot(epochs_range, history['train_f1'], 'b-', label='Train F1')
plt.plot(epochs_range, history['val_f1'], 'r-', label='Val F1')
plt.title(f'{MODEL} F1 Curve')
plt.xlabel('Epoch')
plt.ylabel('F1')
plt.legend()
plt.grid(True)
plt.savefig(plot_f1, dpi=150, bbox_inches='tight')
plt.close()
print(f"F1曲线已保存：{plot_f1}")
