# ae_utils.py
# helpers for Q3 (autoencoders). Uses the split / data loading from cifar_utils.py (Q1).

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from cifar_utils import device, set_seed, SEED, accuracy

BOTTLENECKS = [32, 128, 512]     # three clearly separated sizes (96x, 24x, 6x compression of 3072)
SIGMA = 0.5                      # noise std in NORMALISED units (about 0.12 on the 0-1 pixel scale)


class ConvAE(nn.Module):
    # everything is the same for the three models except d, the size of the bottleneck layer
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.enc_conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),     # 16x16
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),    # 8x8
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),   # 4x4
        )
        self.enc_fc = nn.Linear(128 * 4 * 4, d)       # the bottleneck code
        self.dec_fc = nn.Linear(d, 128 * 4 * 4)
        self.dec_conv = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),   # 8x8
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),    # 16x16
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),                # 32x32
        )

    def encode(self, x):
        return self.enc_fc(self.enc_conv(x).flatten(1))

    def decode(self, z):
        return self.dec_conv(self.dec_fc(z).view(-1, 128, 4, 4))

    def forward(self, x):
        return self.decode(self.encode(x))


def make_gen(seed):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def add_noise(x, sigma, gen=None):
    # gaussian noise. with a generator the noise is fixed / repeatable
    if gen is None:
        return x + sigma * torch.randn_like(x)
    return x + sigma * torch.randn(x.shape, generator=gen, device=x.device)


@torch.no_grad()
def reconstruct(ae, X, bs=1000):
    ae.eval()
    return torch.cat([ae(X[i:i + bs]) for i in range(0, len(X), bs)])


@torch.no_grad()
def encode_all(ae, X, bs=1000):
    ae.eval()
    return torch.cat([ae.encode(X[i:i + bs]) for i in range(0, len(X), bs)])


def mse(a, b):
    return F.mse_loss(a, b).item()


@torch.no_grad()
def predict_probs(model, X, bs=1000):
    model.eval()
    return torch.cat([F.softmax(model(X[i:i + bs]), 1) for i in range(0, len(X), bs)])


def train_ae(ae, X_train, X_val, epochs=30, lr=1e-3, bs=128, sigma=0.0):
    """
    sigma = 0 : normal autoencoder (input = target = clean image)
    sigma > 0 : denoising autoencoder (input = clean + fresh noise every batch, target = clean image)
    Class labels are never used. The weights of the epoch with the best validation MSE are kept.
    """
    ae = ae.to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    if sigma > 0:
        X_val_in = add_noise(X_val, sigma, make_gen(SEED + 100))   # one fixed noisy validation set
    else:
        X_val_in = X_val

    hist = {"train_mse": [], "val_mse": []}
    best, best_state, best_epoch = 1e9, None, 0
    n = len(X_train)

    for ep in range(epochs):
        ae.train()
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, bs):
            xb = X_train[perm[i:i + bs]]
            inp = add_noise(xb, sigma) if sigma > 0 else xb
            loss = F.mse_loss(ae(inp), xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)

        val = mse(reconstruct(ae, X_val_in), X_val)
        hist["train_mse"].append(total / n)
        hist["val_mse"].append(val)
        if val < best:
            best, best_epoch = val, ep
            best_state = {k: v.clone() for k, v in ae.state_dict().items()}
        print(f"epoch {ep+1:3d} | train mse {total/n:.4f} | val mse {val:.4f}")

    ae.load_state_dict(best_state)
    hist["best_val_mse"], hist["best_epoch"] = best, best_epoch + 1
    return hist


# ---------- probes on frozen features (no fine tuning of the encoder) ----------

def standardise(Ztr, *others):
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    return [(Z - mu) / sd for Z in (Ztr,) + others]


def linear_probe(Ztr, ytr, Zva, yva, Zte, yte, wds=(0.0, 1e-4, 1e-3, 1e-2), epochs=30):
    # one linear layer + softmax on the frozen codes. weight decay chosen on validation.
    Ztr, Zva, Zte = standardise(Ztr, Zva, Zte)
    best = None
    for wd in wds:
        set_seed(SEED)
        lin = nn.Linear(Ztr.shape[1], 10).to(device)
        opt = torch.optim.Adam(lin.parameters(), lr=1e-3, weight_decay=wd)
        for _ in range(epochs):
            perm = torch.randperm(len(Ztr), device=device)
            for i in range(0, len(Ztr), 512):
                idx = perm[i:i + 512]
                loss = F.cross_entropy(lin(Ztr[idx]), ytr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            tr = (lin(Ztr).argmax(1) == ytr).float().mean().item()
            va = (lin(Zva).argmax(1) == yva).float().mean().item()
            te = (lin(Zte).argmax(1) == yte).float().mean().item()
        if best is None or va > best["val_acc"]:
            best = {"weight_decay": wd, "train_acc": tr, "val_acc": va, "test_acc": te}
    return best


@torch.no_grad()
def knn_probe(Ztr, ytr, Zva, yva, Zte, yte, ks=(5, 20)):
    # k nearest neighbours (euclidean) on standardised codes, k chosen on validation
    Ztr, Zva, Zte = standardise(Ztr, Zva, Zte)

    def predict(Z, k):
        out = []
        for i in range(0, len(Z), 500):
            dist = torch.cdist(Z[i:i + 500], Ztr)
            idx = dist.topk(k, dim=1, largest=False).indices
            votes = F.one_hot(ytr[idx], 10).sum(1)
            out.append(votes.argmax(1))
        return torch.cat(out)

    val_accs = {k: (predict(Zva, k) == yva).float().mean().item() for k in ks}
    k = max(val_accs, key=val_accs.get)
    return {"k": k, "val_acc": val_accs[k], "test_acc": (predict(Zte, k) == yte).float().mean().item()}


# only used for pictures (approximate standard CIFAR10 stats, display only)
_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
_STD = torch.tensor([0.247, 0.243, 0.261]).view(3, 1, 1)


def to_image(x):
    x = x.detach().cpu() * _STD + _MEAN
    return x.clamp(0, 1).permute(1, 2, 0).numpy()
