"""
finetune_grow.py — 在现有模型基础上"长出"新类别（space/done/backspace/clear 等控制手势）。

做法：把分类头从 N 扩到 N+K，复制原有 N 个类别的权重(backbone 全保留)，新类别随机初始化，
然后在 dataset_custom（含新手势）+ 少量原始数据上微调。新类别按固定顺序追加到末尾。

用法:
    python finetune_grow.py --epochs 16 --device cuda
"""
import os
import argparse
import random
import shutil
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from data.augment import get_train_transforms, get_val_transforms
from model.transfer import build_model

random.seed(42)
CONTROL_ORDER = ["space", "done", "backspace", "clear"]  # 追加顺序固定


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pth")
    p.add_argument("--custom_dir", type=str, default="dataset_custom")
    p.add_argument("--base_dir", type=str, default="dataset")
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--oversample", type=int, default=3)
    p.add_argument("--base_per_class", type=int, default=20)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def list_imgs(root, cls):
    d = os.path.join(root, cls)
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in os.listdir(d)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]


class FileDS(Dataset):
    def __init__(self, items, c2i, tf):
        self.items, self.c2i, self.tf = items, c2i, tf
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, cls = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), self.c2i[cls]


def main():
    args = parse_args()
    device = torch.device("cuda" if (args.device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
    print(f"[Grow] device: {device}")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    old_classes = list(ckpt["classes"])
    n_old = len(old_classes)

    custom_present = [c for c in os.listdir(args.custom_dir)
                      if os.path.isdir(os.path.join(args.custom_dir, c)) and list_imgs(args.custom_dir, c)]
    new_ctrl = [c for c in CONTROL_ORDER if c in custom_present and c not in old_classes]
    extra = [c for c in sorted(custom_present) if c not in old_classes and c not in new_ctrl]
    new_classes = old_classes + new_ctrl + extra
    n_new = len(new_classes)
    c2i = {c: i for i, c in enumerate(new_classes)}
    print(f"[Grow] {n_old} -> {n_new} 类，新增: {new_ctrl + extra}")

    # 构建 n_new 类模型，复制旧权重（backbone 全部 + 分类头前 n_old 行）
    model = build_model(num_classes=n_new, freeze_backbone=False)
    new_sd = model.state_dict()
    old_sd = ckpt["model_state_dict"]
    copied, grown = 0, 0
    with torch.no_grad():
        for k in new_sd:
            if k in old_sd:
                if new_sd[k].shape == old_sd[k].shape:
                    new_sd[k].copy_(old_sd[k]); copied += 1
                elif "classifier.1" in k:  # 扩展的分类头：前 n_old 行复制
                    new_sd[k][:old_sd[k].shape[0]].copy_(old_sd[k]); grown += 1
    model.load_state_dict(new_sd)
    model.to(device)
    print(f"[Grow] 复制权重 {copied} 项，扩展分类头 {grown} 项")

    # 数据：custom 全部类别 85/15；base 仅原有类别防遗忘
    custom_train, custom_val = [], []
    for cls in new_classes:
        imgs = list_imgs(args.custom_dir, cls)
        random.shuffle(imgs)
        if not imgs:
            continue
        ncut = max(1, int(len(imgs) * 0.15)) if len(imgs) >= 4 else 0
        custom_val += [(p, cls) for p in imgs[:ncut]]
        custom_train += [(p, cls) for p in imgs[ncut:]]
    base_items = []
    for cls in old_classes:
        imgs = list_imgs(args.base_dir, cls)
        random.shuffle(imgs)
        base_items += [(p, cls) for p in imgs[:args.base_per_class]]
    train_items = custom_train * args.oversample + base_items
    random.shuffle(train_items)
    print(f"[Grow] custom train={len(custom_train)} val={len(custom_val)} | base={len(base_items)} | "
          f"训练样本(含过采样)={len(train_items)}")

    pin = (device.type == "cuda")
    train_loader = DataLoader(FileDS(train_items, c2i, get_train_transforms()), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(FileDS(custom_val, c2i, get_val_transforms()), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers, pin_memory=pin) if custom_val else None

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

    bak = args.checkpoint.replace(".pth", f"_{n_old}cls.pth")
    if not os.path.exists(bak):
        shutil.copyfile(args.checkpoint, bak)
        print(f"[Grow] 备份原模型 -> {bak}")

    print(f"[Grow] 微调前(新类别还没学) 你的留出准确率: {evaluate():.4f}")
    best = -1.0
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); corr = tot = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = crit(out, y)
            loss.backward(); opt.step()
            corr += (out.argmax(1) == y).sum().item(); tot += y.size(0)
        vacc = evaluate()
        print(f"epoch {ep}/{args.epochs} | train_acc {corr/tot:.4f} | YOUR val_acc {vacc:.4f} | {time.time()-t0:.0f}s", flush=True)
        if val_loader is None or vacc >= best:
            best = vacc if val_loader is not None else best
            torch.save({
                "epoch": ep, "model_state_dict": model.state_dict(),
                "num_classes": n_new, "classes": new_classes,
                "val_acc": (vacc if val_loader is not None else ckpt.get("val_acc")),
                "grown_from": n_old,
            }, args.checkpoint)

    print(f"\n[Grow] 完成。{n_new} 类已保存到 {args.checkpoint}（旧 {n_old} 类备份在 {bak}）")
    print(f"[Grow] 类别顺序: {new_classes}")


if __name__ == "__main__":
    main()
