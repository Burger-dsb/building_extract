from .sam_adapter import SAMAdapter
from .sam_lora import SAMLoRA
from .egeunet import EGEUNet
from .unetformer import UnetFormer
from .segformer import SegFormer
from .sam_lora_ovp import SAMLoRAOVP
from .SegEarthOV3FT import SegEarthOV3FT

def build_model(model_name, in_channels=3, num_classes=1, sam_ckpt=None):
    """
    统一模型构建函数
    :param model_name: 模型名（sam_adapter/sam_lora/egeunet/unetformer）
    :param in_channels: 输入通道数
    :param num_classes: 输出类别数
    :param sam_ckpt: SAM权重路径（仅SAM系列需要）
    :return: 模型实例
    """
    if model_name == 'sam_adapter':
        return SAMAdapter(in_channels=in_channels, num_classes=num_classes, sam_ckpt=sam_ckpt)
    elif model_name == 'sam_lora_ovp':  # 新增这一段
        return SAMLoRAOVP(in_channels=in_channels, num_classes=num_classes, sam_ckpt=sam_ckpt)
    elif model_name == 'sam_lora':
        return SAMLoRA(in_channels=in_channels, num_classes=num_classes, sam_ckpt=sam_ckpt)
    elif model_name == 'egeunet':
        return EGEUNet(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'unetformer':
        return UnetFormer(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'segformer':
        return SegFormer(in_channels=in_channels, num_classes=num_classes)
    elif model_name == 'segearth_ov3ft':
        return SegEarthOV3FT(in_channels=in_channels, num_classes=num_classes, sam_ckpt=sam_ckpt)
    else:
        raise ValueError(f"不支持的模型：{model_name}，可选：sam_adapter/sam_lora/sam_lora_ovp/egeunet/unetformer/segformer/segearth_ov3ft")
