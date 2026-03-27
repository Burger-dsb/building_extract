import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
# 在 utils.py 开头加上这一行
from config import FP16


# ========== 损失函数（Dice+BCELoss，更稳定） ==========
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        # Dice Loss
        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum(dim=(2, 3))
        union = pred_sigmoid.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = 1 - (2. * intersection + 1e-6) / (union + 1e-6)

        # BCE Loss
        bce = self.bce(pred, target)

        # 加权融合
        return 0.5 * dice.mean() + 0.5 * bce


class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _edge(self, x):
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)

    def forward(self, pred, target):
        pred_edge = self._edge(torch.sigmoid(pred))
        target_edge = self._edge(target)
        return F.l1_loss(pred_edge, target_edge)


class DiceBCEBoundaryLoss(nn.Module):
    def __init__(self, boundary_weight=0.2):
        super().__init__()
        self.base_loss = DiceBCELoss()
        self.boundary_loss = BoundaryLoss()
        self.boundary_weight = boundary_weight

    def forward(self, pred, target):
        return self.base_loss(pred, target) + self.boundary_weight * self.boundary_loss(pred, target)


# ========== 评价指标（mIoU） ==========
def iou_score(pred, target, threshold=0.5):
    """计算单批次IoU"""
    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) - intersection
    return (intersection + 1e-6) / (union + 1e-6)


def miou_score(preds, targets, threshold=0.5):
    """计算平均IoU"""
    ious = []
    for pred, target in zip(preds, targets):
        ious.append(iou_score(pred.unsqueeze(0), target.unsqueeze(0)))
    return torch.mean(torch.stack(ious))


def dice_score(pred, target, threshold=0.5):
    """计算 Dice 系数"""
    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum(dim=(2, 3))
    return (2. * intersection + 1e-6) / (pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + 1e-6)


def precision_score(pred, target, threshold=0.5):
    """计算 Precision"""
    pred = (torch.sigmoid(pred) > threshold).float()
    tp = (pred * target).sum(dim=(2, 3))
    fp = (pred * (1 - target)).sum(dim=(2, 3))
    return (tp + 1e-6) / (tp + fp + 1e-6)


def recall_score(pred, target, threshold=0.5):
    """计算 Recall"""
    pred = (torch.sigmoid(pred) > threshold).float()
    tp = (pred * target).sum(dim=(2, 3))
    fn = ((1 - pred) * target).sum(dim=(2, 3))
    return (tp + 1e-6) / (tp + fn + 1e-6)


def f1_score(pred, target, threshold=0.5):
    """计算 F1 分数"""
    prec = precision_score(pred, target, threshold)
    rec = recall_score(pred, target, threshold)
    return (2 * prec * rec + 1e-6) / (prec + rec + 1e-6)


# ========== 数据加载器 ==========
def get_loader(dataset, batch_size, num_workers, shuffle=True):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        drop_last=True if shuffle else False  # 训练集丢弃最后不完整批次
    )


# ========== 混合精度训练工具 ==========
def get_scaler():
    return GradScaler() if torch.cuda.is_available() and FP16 else None


# ========== SAM专用Prompt生成（修复SAM前向逻辑） ==========
def get_sam_prompt(img_size):
    """生成SAM默认的box prompt（覆盖整图）"""
    boxes = torch.tensor([[0, 0, img_size, img_size]], dtype=torch.float32)
    return boxes
