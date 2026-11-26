# cifar_utils.py
# shared stuff for all questions (first introduced in Q1, reused later)

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from sklearn.model_selection import train_test_split

ROLL = "p26ai0009"
# seed = all digits of roll number in order -> "260009"
SEED = int("".join(c for c in ROLL if c.isdigit()))

device = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_split(y_all, path="split.npz"):
    # one stratified 45000 / 5000 split, saved so every script uses the same one
    if os.path.exists(path):
        s = np.load(path)
        return s["train_idx"], s["val_idx"]
    idx = np.arange(len(y_all))
    train_idx, val_idx = train_test_split(
        idx, test_size=5000, stratify=y_all, random_state=SEED
    )
    np.savez(path, train_idx=train_idx, val_idx=val_idx)
    return train_idx, val_idx


def load_data(root="data"):
    train_set = datasets.CIFAR10(root=root, train=True, download=True)
    test_set = datasets.CIFAR10(root=root, train=False, download=True)

    X_all = torch.tensor(train_set.data, dtype=torch.float32) / 255.0   # N,32,32,3
    y_all = np.array(train_set.targets)
    X_test = torch.tensor(test_set.data, dtype=torch.float32) / 255.0
    y_test = torch.tensor(test_set.targets)

    X_all = X_all.permute(0, 3, 1, 2)      # N,3,32,32
    X_test = X_test.permute(0, 3, 1, 2)

    train_idx, val_idx = make_split(y_all)

    X_train, y_train = X_all[train_idx], torch.tensor(y_all[train_idx])
    X_val, y_val = X_all[val_idx], torch.tensor(y_all[val_idx])

    # normalise using only the training split stats
    mean = X_train.mean(dim=(0, 2, 3), keepdim=True)
    std = X_train.std(dim=(0, 2, 3), keepdim=True)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std

    return {
        "X_train": X_train.to(device), "y_train": y_train.to(device),
        "X_val": X_val.to(device), "y_val": y_val.to(device),
        "X_test": X_test.to(device), "y_test": y_test.to(device),
    }


# ---------------- models ----------------

class MLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        layers = []
        in_dim = 3 * 32 * 32
        for h in hidden:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU())
            in_dim = h
        layers.append(nn.Linear(in_dim, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x.flatten(1))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 8x8
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                                  # 4x4
        )
        self.fc = nn.Linear(256 * 4 * 4, 10)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------- training ----------------

def augment(x):
    # very simple augmentation: random horizontal flip + random shift (up to 4 px)
    # the same shift is used for the whole batch to keep the code short
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    dx, dy = np.random.randint(-4, 5, size=2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(2, 3))


def accuracy(model, X, y, bs=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            pred = model(X[i:i + bs]).argmax(1)
            correct += (pred == y[i:i + bs]).sum().item()
    return correct / len(X)


def avg_loss(model, X, y, bs=1000):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(X), bs):
            total += loss_fn(model(X[i:i + bs]), y[i:i + bs]).item()
    return total / len(X)


def train_model(model, X_train, y_train, X_val, y_val,
                epochs=30, lr=1e-3, bs=128, extra_evals=None,
                aug=False, weight_decay=0.0, keep_final=False):
    """
    Plain Adam training. Logs every epoch.
    extra_evals: optional dict  name -> (X, y, y_true) where we log
    accuracy against y and against y_true (used in the memorisation exp).
    Keeps the weights of the best validation epoch and loads them at the end.
    NOTE: never pass the test set in here.
    """
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    if extra_evals:
        for name in extra_evals:
            hist[name + "_acc_given"] = []
            hist[name + "_acc_true"] = []

    best_val, best_epoch, best_state = -1, 0, None
    n = len(X_train)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            xb = X_train[idx]
            if aug:
                xb = augment(xb)
            loss = loss_fn(model(xb), y_train[idx])
            loss.backward()
            opt.step()

        tr_acc = accuracy(model, X_train, y_train)
        tr_loss = avg_loss(model, X_train, y_train)
        va_acc = accuracy(model, X_val, y_val)
        va_loss = avg_loss(model, X_val, y_val)
        hist["train_acc"].append(tr_acc)
        hist["train_loss"].append(tr_loss)
        hist["val_acc"].append(va_acc)
        hist["val_loss"].append(va_loss)

        if extra_evals:
            for name, (Xe, ye, ye_true) in extra_evals.items():
                hist[name + "_acc_given"].append(accuracy(model, Xe, ye))
                hist[name + "_acc_true"].append(accuracy(model, Xe, ye_true))

        if va_acc > best_val:
            best_val, best_epoch = va_acc, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(f"epoch {ep+1:3d} | train {tr_acc:.3f} | val {va_acc:.3f} | val loss {va_loss:.3f}")

    if keep_final:
        hist["final_state"] = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    hist["best_epoch"] = best_epoch
    return hist


# ---------------- added for Q2 ----------------

def make_perm_fn(seed=SEED):
    # one FIXED random shuffle of the 32x32 pixel positions.
    # the same shuffle is used for every image and every channel,
    # so each pixel keeps its own (R,G,B) values, only its position changes
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(32 * 32, generator=g).to(device)

    def fn(x):
        n = x.size(0)
        return x.flatten(2)[:, :, perm].reshape(n, 3, 32, 32)
    return fn


def gray_fn(x):
    # remove colour: average the 3 channels and copy it back to 3 channels
    # (so the models keep exactly the same input shape)
    return x.mean(1, keepdim=True).repeat(1, 3, 1, 1)


def blur_fn(x):
    # keep colour but throw away fine detail: 32x32 -> 4x4 -> back to 32x32
    return F.interpolate(F.avg_pool2d(x, 8), size=32, mode="bilinear", align_corners=False)


def transform_data(data, fn, bs=5000):
    # apply the SAME transform to train, val and test
    out = dict(data)
    for k in ["X_train", "X_val", "X_test"]:
        X = data[k]
        out[k] = torch.cat([fn(X[i:i + bs]) for i in range(0, len(X), bs)])
    return out


def sweep_and_evaluate(build, data, lrs, epochs=30, extra_seeds=(1, 2), ckpt=None):
    """
    1) try every lr in lrs (seed = SEED), pick the one with best VALIDATION accuracy
    2) test accuracy of that model (test is only used after the lr is fixed)
    3) retrain with extra seeds at the chosen lr to see how much results move
    """
    best, sweep = None, {}
    for lr in lrs:
        print("--- lr", lr)
        set_seed(SEED)
        model = build()
        hist = train_model(model, data["X_train"], data["y_train"],
                           data["X_val"], data["y_val"], epochs=epochs, lr=lr)
        val = max(hist["val_acc"])
        sweep[str(lr)] = val
        if best is None or val > best["val"]:
            best = {"model": model, "val": val, "lr": lr, "hist": hist}

    if len(lrs) > 1 and best["lr"] in (lrs[0], lrs[-1]):
        print("WARNING: best lr is at the edge of the grid")

    model = best["model"]
    test_acc = accuracy(model, data["X_test"], data["y_test"])
    if ckpt:
        torch.save(model.state_dict(), ckpt)

    seed_vals, seed_tests = [best["val"]], [test_acc]
    for s in extra_seeds:
        print("--- extra seed", s)
        set_seed(SEED + s)
        m = build()
        h = train_model(m, data["X_train"], data["y_train"],
                        data["X_val"], data["y_val"], epochs=epochs, lr=best["lr"])
        seed_vals.append(max(h["val_acc"]))
        seed_tests.append(accuracy(m, data["X_test"], data["y_test"]))

    return {
        "lr": best["lr"], "lr_sweep_val_acc": sweep, "best_epoch": best["hist"]["best_epoch"] + 1,
        "val_acc": best["val"], "test_acc": test_acc,
        "final_train_acc": best["hist"]["train_acc"][-1],
        "seed_val_accs": seed_vals, "seed_test_accs": seed_tests,
        "test_mean": float(np.mean(seed_tests)), "test_std": float(np.std(seed_tests)),
    }
