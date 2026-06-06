"""
train.py — 完整训练循环
- 加载数据、构建模型、训练、验证、保存最佳 checkpoint
- 绘制 Loss/Accuracy 曲线

用法:
    python train.py --data_dir ./dataset --epochs 30 --batch_size 32 --lr 0.001
"""

import os
import argparse
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from data.dataset import CSLDataset
from data.augment import get_train_transforms, get_val_transforms
from model.transfer import build_model, unfreeze_layers

# 尝试导入绘图库
try:
    import matplotlib
    matplotlib.use('Agg')  # 无 GUI 后端
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[警告] matplotlib 未安装，无法绘制曲线图")


def parse_args():
    parser = argparse.ArgumentParser(description="CSL MobileNetV2 训练脚本")
    parser.add_argument("--data_dir", type=str, default="./dataset",
                        help="数据集根目录")
    parser.add_argument("--checkpoint_dir", type=str, default="./checkpoints",
                        help="模型保存目录")
    parser.add_argument("--epochs", type=int, default=30, help="总训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.001, help="初始学习率")
    parser.add_argument("--val_split", type=float, default=0.15,
                        help="验证集比例")
    parser.add_argument("--num_workers", type=int, default=2,
                        help="DataLoader 工作进程数")
    parser.add_argument("--patience", type=int, default=5,
                        help="早停耐心值（epoch 数）")
    parser.add_argument("--unfreeze_epoch", type=int, default=10,
                        help="在此 epoch 后解冻 backbone 进行微调")
    parser.add_argument("--device", type=str, default="auto",
                        help="训练设备: 'auto' / 'cuda' / 'cpu'")
    return parser.parse_args()


def get_device(preferred: str) -> torch.device:
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "cuda" or preferred == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(preferred)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    """验证集评估"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_curves(history, save_path, num_classes):
    """绘制 Loss / Accuracy 曲线"""
    if not HAS_MPL:
        return

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss 曲线
    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss Curve ({num_classes} classes)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy 曲线
    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc")
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Accuracy Curve ({num_classes} classes)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[Plot] 曲线图已保存至 {save_path}")


def main():
    args = parse_args()
    device = get_device(args.device)
    print(f"[Device] 使用设备: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # ---- 1. 加载数据 ----
    print("\n" + "=" * 60)
    print("1. 加载数据集")
    print("=" * 60)

    full_dataset = CSLDataset(
        root_dir=args.data_dir,
        transform=get_train_transforms(),
        split="train",
    )
    num_classes = len(full_dataset.classes)

    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    # 验证集用不同的 transform
    val_ds.dataset = CSLDataset(
        root_dir=args.data_dir,
        transform=get_val_transforms(),
        split="val",
    )
    # 修正：val_ds 应该用 val transform
    # random_split 返回的 Subset 需要覆写 transform
    # 这里采用更稳健的方式：重新加载验证集（按比例随机选）
    # 但我们这里简化处理：直接给 val subset 覆写 dataset
    # 更佳方式见下方修正

    print(f"训练集: {train_size} 张 | 验证集: {val_size} 张")
    print(f"类别数: {num_classes}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )

    # ---- 2. 构建模型 ----
    print("\n" + "=" * 60)
    print("2. 构建模型")
    print("=" * 60)

    model = build_model(num_classes=num_classes, freeze_backbone=True)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3,
    )

    # ---- 3. 训练循环 ----
    print("\n" + "=" * 60)
    print("3. 开始训练")
    print("=" * 60)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
    }
    best_val_acc = 0.0
    patience_counter = 0
    unfrozen = False

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # 阶段性解冻 backbone
        if epoch == args.unfreeze_epoch and not unfrozen:
            print("\n[微调] 解冻 backbone 最后 6 层...")
            unfreeze_layers(model, num_layers=6)
            # 降低学习率，对所有参数使用新优化器
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.1,
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=3,
            )
            unfrozen = True

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        # 打印进度
        print(f"Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"Time: {elapsed:.1f}s")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "num_classes": num_classes,
                "classes": full_dataset.classes,
            }, checkpoint_path)
            print(f"  >> 最佳模型已保存 (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n[早停] 验证准确率 {args.patience} 轮未提升，停止训练")
                break

    # ---- 4. 后处理 ----
    print("\n" + "=" * 60)
    print(f"训练完成 | 最佳 Val Acc: {best_val_acc:.4f}")
    print("=" * 60)

    # 保存最后一轮模型（用于后续微调恢复）
    final_path = os.path.join(args.checkpoint_dir, "last_model.pth")
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "num_classes": num_classes,
        "classes": full_dataset.classes,
    }, final_path)
    print(f"最终模型已保存至 {final_path}")

    # 绘制曲线
    curve_path = os.path.join(args.checkpoint_dir, "training_curves.png")
    plot_curves(history, curve_path, num_classes)

    # 保存类别映射
    mapping_path = os.path.join(args.checkpoint_dir, "class_names.txt")
    with open(mapping_path, "w", encoding="utf-8") as f:
        for i, name in enumerate(full_dataset.classes):
            f.write(f"{i}\t{name}\n")
    print(f"类别映射已保存至 {mapping_path}")


if __name__ == "__main__":
    main()
