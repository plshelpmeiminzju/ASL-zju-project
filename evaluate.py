"""
evaluate.py — 在留出测试集 (testset/) 上评估训练好的模型
用法:
    python evaluate.py --checkpoint ./checkpoints/best_model.pth --data_dir ./testset
"""
import argparse
import torch
from torch.utils.data import DataLoader

from data.dataset import CSLDataset
from data.augment import get_val_transforms
from model.transfer import build_model


def parse_args():
    p = argparse.ArgumentParser(description="评估测试集准确率")
    p.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth")
    p.add_argument("--data_dir", type=str, default="./testset")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Eval] device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    num_classes = ckpt.get("num_classes", 36)
    classes = ckpt.get("classes", [str(i) for i in range(num_classes)])

    model = build_model(num_classes=num_classes, freeze_backbone=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    ds = CSLDataset(root_dir=args.data_dir, transform=get_val_transforms(), split="test")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    total = 0
    correct = 0
    per_cls_total = [0] * num_classes
    per_cls_correct = [0] * num_classes
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        for p_, l_ in zip(preds.tolist(), labels.tolist()):
            per_cls_total[l_] += 1
            if p_ == l_:
                per_cls_correct[l_] += 1

    acc = correct / total if total else 0.0
    print(f"\n[Eval] 测试集总准确率: {acc:.4f}  ({correct}/{total})")
    print("[Eval] 每类准确率:")
    worst = []
    for i, name in enumerate(classes):
        if per_cls_total[i]:
            a = per_cls_correct[i] / per_cls_total[i]
            worst.append((a, name))
            print(f"   {name:>2}: {a:.3f}  ({per_cls_correct[i]}/{per_cls_total[i]})")
    worst.sort()
    print("\n[Eval] 最难的 5 类:", ", ".join(f"{n}={a:.2f}" for a, n in worst[:5]))


if __name__ == "__main__":
    main()
