import torch

# ========== 核心配置：改这里切换模型 ==========
MODEL = 'sam_lora'  # 可选：sam_adapter / sam_lora / egeunet / unetformer/segformer/sam_lora_ovp/segearth_ov3ft

# ========== 可选：自定义提示文本（在训练/测试时可动态修改） ==========
PROMPT_TEXT = "建筑物"  # 可改为“房屋”“楼房”“建筑”等

# ========== 数据配置 ==========
DATA_ROOT = "./SegFVG"  # 数据集根目录
IMG_SIZE = 512                # 输入尺寸（小显存建议512）
IN_CHANNELS = 3               # 输入通道数
NUM_CLASSES = 1               # 类别数（建筑物提取为二分类，输出1通道）

# ========== 训练配置（小显存优化） ==========
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 1                # 8GB显存必须设为1
ACCUM_STEPS = 8               # 梯度累积（等效batch=8）
EPOCHS = 50                   # 训练轮数
LR = 1e-4                     # 学习率（SAM-LoRA建议1e-4，其他模型建议1e-3）
NUM_WORKERS = 0               # Windows设0，Linux设4
FP16 = True                   # 混合精度训练（显存再降50%）

SCHEDULER = 'plateau'        # 学习率调度器：'plateau' / 'cosine' / None
SCHEDULER_PATIENCE = 5        # ReduceLROnPlateau 监控轮数
SCHEDULER_FACTOR = 0.5        # 学习率衰减系数
WARMUP_EPOCHS = 3            # Warmup 轮数（设为0则不使用）

EARLY_STOP_PATIENTE = 15      # 早停轮数（设为0则不使用）
GRAD_CLIP = 1.0              # 梯度裁剪阈值（设为0则不裁剪）

# ========== 保存配置 ==========
SAVE_DIR = "./checkpoints"    # 模型保存路径
LOG_DIR = "./logs"            # 日志路径
SAM_CKPT = "./sam_vit_b_01ec64.pth"  # SAM权重路径（sam_lora_ovp用vit_b版本）