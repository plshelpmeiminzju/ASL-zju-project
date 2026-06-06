"""
loocv_check.py — honest cross-person evaluation (leave-one-participant-out).
Trains on participants P1..P9, tests on the completely-unseen P10.
Reveals real-world generalization (vs the leaky same-person split that scored 99.99%).
Run: python loocv_check.py
"""
import os, re, time
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from data.augment import get_train_transforms, get_val_transforms
from model.transfer import build_model, unfreeze_layers

HOLDOUT = "P10"
ROOTS = ["dataset", "testset"]


def gather():
    classes, items = set(), []
    for root in ROOTS:
        for cls in os.listdir(root):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            classes.add(cls)
            for f in os.listdir(d):
                m = re.match(r'(P\d+)_', f)
                if m:
                    items.append((os.path.join(d, f), cls, m.group(1)))
    classes = sorted(classes)
    return classes, {c: i for i, c in enumerate(classes)}, items


class DS(Dataset):
    def __init__(self, files, c2i, tf):
        self.files, self.c2i, self.tf = files, c2i, tf
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        p, cls, _ = self.files[i]
        return self.tf(Image.open(p).convert("RGB")), self.c2i[cls]


def main():
    classes, c2i, items = gather()
    train = [x for x in items if x[2] != HOLDOUT]
    test = [x for x in items if x[2] == HOLDOUT]
    print(f"classes={len(classes)} | train(P1-P9)={len(train)} | test(unseen {HOLDOUT})={len(test)}", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr = DataLoader(DS(train, c2i, get_train_transforms()), batch_size=128,
                    shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    teL = DataLoader(DS(test, c2i, get_val_transforms()), batch_size=256,
                     shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = build_model(len(classes), freeze_backbone=True).to(dev)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.classifier.parameters(), lr=1e-3)
    EPOCHS, UNFREEZE = 12, 4

    @torch.no_grad()
    def evaluate():
        model.eval(); c = t = 0
        for x, y in teL:
            x, y = x.to(dev), y.to(dev)
            c += (model(x).argmax(1) == y).sum().item(); t += y.size(0)
        return c / t

    for ep in range(1, EPOCHS + 1):
        if ep == UNFREEZE:
            unfreeze_layers(model, 6)
            opt = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
        t0 = time.time()
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        acc = evaluate()
        print(f"epoch {ep}/{EPOCHS}: UNSEEN-PERSON ({HOLDOUT}) acc = {acc:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== Real cross-person accuracy on unseen {HOLDOUT}: {evaluate():.4f} ===", flush=True)
    print("(Compare to the 99.99% leaky same-person test.)", flush=True)


if __name__ == "__main__":
    main()
