"""
finetune.py — 用你采集的样本 (dataset_custom/) 微调模型，缩小"摄像头域差"。

策略：
- 以你的样本为主（按比例过采样），并混入少量原始 dataset/ 样本以防"遗忘"其它类。
- 用 checkpoint 里保存的类别顺序做标签映射，保证与现有模型一致。
- 在你的留出样本上验证，保存最佳到 best_model.pth（自动备份旧权重）。

用法:
    python finetune.py            # 默认微调 ./checkpoints/best_model.pth
"""
import os
import argparse
import random
import shutil
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image

from data.augment import get_train_transforms, get_val_transforms
from model.transfer import build_model

random.seed(42)


def parse_args():
    p = argparse.ArgumentParser(description="用自定义样本微调")
    p.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth")
    p.add_argument("--custom_dir", type=str, default="dataset_custom")
    p.add_argument("--base_dir", type=str, default="dataset")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--oversample", type=int, default=3, help="自定义样本过采样倍数")
    p.add_argument("--base_per_class", type=int, default=20, help="每类混入多少原始样本防遗忘")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


class FileListDS(Dataset):
    def __init__(self, items, c2i, tf):
        self.items, self.c2i, self.tf = items, c2i, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, cls = self.items[i]
        return self.tf(Image.open(path).convert("RGB")), self.c2i[cls]


def list_class_images(root, cls):
    d = os.path.join(root, cls)
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in os.listdir(d)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]


def main():
    args = parse_args()
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[Finetune] device: {device}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = ckpt.get("classes")
    if classes is None:
        raise RuntimeError("checkpoint 缺少 classes 列表")
    c2i = {c: i for i, c in enumerate(classes)}

    # 1) 收集自定义样本，按类 85/15 切 train/val
    custom_train, custom_val = [], []
    per_class_custom = {}
    for cls in classes:
        imgs = list_class_images(args.custom_dir, cls)
        random.shuffle(imgs)
        per_class_custom[cls] = len(imgs)
        if not imgs:
            continue
        ncut = max(1, int(len(imgs) * 0.15)) if len(imgs) >= 4 else 0
        custom_val += [(p, cls) for p in imgs[:ncut]]
        custom_train += [(p, cls) for p in imgs[ncut:]]
    if not custom_train:
        raise RuntimeError(f"在 {args.custom_dir}/ 没找到样本，请先运行 capture_samples.py 采集")
    covered = [c for c in classes if per_class_custom[c] > 0]
    print(f"[Finetune] 自定义样本: {sum(per_class_custom.values())} 张，覆盖 {len(covered)}/{len(classes)} 类")
    print(f"           train={len(custom_train)} val={len(custom_val)}")

    # 2) 混入少量原始样本（防遗忘）
    base_items = []
    for cls in classes:
        imgs = list_class_images(args.base_dir, cls)
        random.shuffle(imgs)
        base_items += [(p, cls) for p in imgs[:args.base_per_class]]
    print(f"[Finetune] 混入原始样本: {len(base_items)} 张 (每类≤{args.base_per_class})")

    # 3) 组装训练集：自定义过采样 + 原始子集
    train_items = custom_train * args.oversample + base_items
    random.shuffle(train_items)
    train_ds = FileListDS(train_items, c2i, get_train_transforms())
    val_ds = FileListDS(custom_val, c2i, get_val_transforms()) if custom_val else None
    print(f"[Finetune] 训练样本(含过采样): {len(train_items)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = (DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
                  if val_ds else None)

    # 4) 加载模型 + 全量微调（低学习率）
    model = build_model(num_classes=len(classes), freeze_backbone=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=args.lr)

    @torch.no_grad()
    def evaluate():
        if val_loader is None:
            return float("nan")
        model.eval(); c = t = 0
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
        return c / t if t else float("nan")

    # backup current weights
    bak = args.checkpoint.replace(".pth", "_prefinetune.pth")
    if not os.path.exists(bak):
        shutil.copyfile(args.checkpoint, bak)
        print(f"[Finetune] 已备份原权重 -> {bak}")

    base_acc = evaluate()
    print(f"[Finetune] 微调前 在你的留出样本上的准确率: {base_acc:.4f}")

    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss = corr = tot = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * x.size(0)
            corr += (out.argmax(1) == y).sum().item(); tot += y.size(0)
        vacc = evaluate()
        print(f"epoch {ep}/{args.epochs} | train_loss {run_loss/tot:.4f} "
              f"train_acc {corr/tot:.4f} | YOUR val_acc {vacc:.4f} | {time.time()-t0:.0f}s", flush=True)
        if val_loader is None or vacc >= best:
            best = vacc if val_loader is not None else best
            torch.save({
                "epoch": ep,
                "model_state_dict": model.state_dict(),
                "num_classes": len(classes),
                "classes": classes,
                "val_acc": (vacc if val_loader is not None else ckpt.get("val_acc")),
                "finetuned_on": args.custom_dir,
            }, args.checkpoint)

    print(f"\n[Finetune] 完成。你的留出样本: {base_acc:.4f} -> {best:.4f}")
    print(f"[Finetune] 新模型已保存到 {args.checkpoint}（旧权重备份在 {bak}）")


if __name__ == "__main__":
    main()
