"""
MobileNetV2 迁移学习模型
- 加载 ImageNet 预训练权重
- 冻结浅层特征提取层
- 替换分类头为手语类别数
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    """构建 MobileNetV2 迁移学习模型

    Args:
        num_classes: 手语类别数（输出维度）
        freeze_backbone: 是否冻结 backbone（默认 True，仅训练分类头）

    Returns:
        model: 配置好的 MobileNetV2 模型
    """
    # 加载预训练 MobileNetV2
    print(f"[Model] 加载 MobileNetV2 预训练权重 (ImageNet)...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        # 冻结所有 backbone 参数
        print("[Model] 冻结 backbone，仅训练分类头")
        for param in model.features.parameters():
            param.requires_grad = False

    # 替换分类器最后一层
    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, num_classes)
    print(f"[Model] 分类头: Linear({in_features} → {num_classes})")

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] 总参数: {total_params:,} | 可训练: {trainable_params:,} "
          f"({100 * trainable_params / total_params:.1f}%)")

    return model


def unfreeze_layers(model: nn.Module, num_layers: int = -1):
    """解冻最后 num_layers 个 block（用于微调阶段）

    Args:
        model: MobileNetV2 模型
        num_layers: 要解冻的 block 数，-1 表示全部解冻
    """
    layers = list(model.features.children())
    if num_layers == -1:
        num_layers = len(layers)

    for layer in layers[-num_layers:]:
        for param in layer.parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] 解冻后 {num_layers} 层 → 可训练参数: {trainable:,}")


# ---- 测试 ----
if __name__ == "__main__":
    model = build_model(num_classes=27, freeze_backbone=True)
    # 模拟输入
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    print(f"输入 shape: {x.shape} → 输出 shape: {y.shape}")
    print(f"预测类别: {y.argmax(dim=1).item()}")
