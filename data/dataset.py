"""
CSL Dataset — 中文手语数据集加载器
继承 torch.utils.data.Dataset，读取 dataset/类别名/图片.jpg 结构
"""

import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset


class CSLDataset(Dataset):
    """中文手语数据集

    预期目录结构:
        dataset/
        ├── A/
        │   ├── img_001.jpg
        │   └── img_002.jpg
        ├── B/
        │   └── ...
        └── ...

    Args:
        root_dir: 数据集根目录路径
        transform: torchvision transforms 组合（可选）
        split: 'train' / 'val' / 'test'（用于日志，不影响加载逻辑）
    """

    def __init__(self, root_dir: str, transform=None, split: str = "train"):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split

        if not self.root_dir.exists():
            raise FileNotFoundError(f"数据集目录不存在: {self.root_dir}")

        # 扫描所有类别文件夹（按字母排序以保证可复现）
        self.classes = sorted([
            d.name for d in self.root_dir.iterdir()
            if d.is_dir() and not d.name.startswith('.')
        ])
        if len(self.classes) == 0:
            raise RuntimeError(f"在 {self.root_dir} 中未找到任何类别文件夹！")

        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.idx_to_class = {i: cls_name for cls_name, i in self.class_to_idx.items()}

        # 收集所有图片路径和标签
        # 注意：Windows 文件系统大小写不敏感，glob('*.jpg') 和 glob('*.JPG')
        # 会重复匹配同一文件，导致样本翻倍与 train/val 泄漏。这里按后缀去重。
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
        self.samples = []
        for cls_name in self.classes:
            cls_dir = self.root_dir / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in valid_exts:
                    self.samples.append((str(img_path), self.class_to_idx[cls_name]))

        if len(self.samples) == 0:
            raise RuntimeError(f"在 {self.root_dir} 中未找到任何图片文件！")

        print(f"[CSLDataset] split={split} | {len(self.classes)} 个类别 | {len(self.samples)} 张图片")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # 用 PIL 读取图片并转为 RGB
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_name(self, idx: int) -> str:
        """根据类别索引返回类别名"""
        return self.idx_to_class.get(idx, "unknown")


# ---- 快速测试 ----
if __name__ == "__main__":
    from torchvision import transforms

    # 简单 transform（不依赖 augment.py）
    basic_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    # 使用时改为你的数据集路径
    ds = CSLDataset(root_dir="./dataset", transform=basic_transform, split="train")
    img, label = ds[0]
    print(f"第一张图片 shape: {img.shape}, 标签: {label} ({ds.get_class_name(label)})")
    print(f"所有类别: {ds.classes}")
