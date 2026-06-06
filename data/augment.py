"""
数据增强模块
- 训练集：随机翻转 + 色彩抖动 + 随机旋转 + Resize + Normalize
- 验证/测试集：仅 Resize + Normalize
"""

from torchvision import transforms

# ImageNet 预训练模型的均值与标准差（MobileNetV2 使用这些值）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 输入尺寸（MobileNetV2 标准输入）
INPUT_SIZE = 224


def get_train_transforms() -> transforms.Compose:
    """训练集数据增强（强化版，提升对真实摄像头/新用户的泛化）。

    原版只有翻转/色彩/小角度旋转，模型容易过拟合到「居中、白底、固定尺度」的
    采集风格。这里加入随机缩放裁剪、透视、模糊、随机遮挡，模拟摄像头下手部
    位置/尺度/光照/背景的变化，缩小跨人/跨设备的泛化差距。
    """
    return transforms.Compose([
        # 随机缩放+裁剪：模拟手部在画面中大小与位置的变化
        transforms.RandomResizedCrop(INPUT_SIZE, scale=(0.65, 1.0), ratio=(0.6, 1.5)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        # 随机遮挡：提升对部分遮挡/裁剪不准的鲁棒性
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def get_val_transforms() -> transforms.Compose:
    """验证/测试集预处理：仅 Resize + 归一化"""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_demo_transforms() -> transforms.Compose:
    """Demo 推理时对 ROI 的预处理（与 val 一致，但不用 ToTensor → 已在代码中手动转换）"""
    return transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---- 测试 ----
if __name__ == "__main__":
    from PIL import Image
    import numpy as np

    # 模拟一张图片
    fake_img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))

    train_tf = get_train_transforms()
    val_tf = get_val_transforms()

    t = train_tf(fake_img)
    v = val_tf(fake_img)

    print(f"训练 transform 输出 shape: {t.shape}, range: [{t.min():.3f}, {t.max():.3f}]")
    print(f"验证 transform 输出 shape: {v.shape}, range: [{v.min():.3f}, {v.max():.3f}]")
