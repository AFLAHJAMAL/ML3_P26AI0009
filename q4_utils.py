# q4_utils.py
# helpers for Q4.
# Fixed representation for Q4: the 512-d bottleneck code of the clean autoencoder chosen in Q3(a)
# (frozen, computed from clean images, then standardised with the training mean / std).
# It is not changed anywhere in Q4.

import os
import json
import numpy as np
import torch
from cifar_utils import load_data, device, SEED
from ae_utils import ConvAE, encode_all

N_PER_CLASS = 1000      # SVM training subset: 1000 images per class = 10,000 images
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def get_codes(path="ckpt/q4_codes.npz"):
    if os.path.exists(path):
        f = np.load(path)
        return {k: f[k] for k in f.files}

    d = json.load(open("q3_a_results.json"))["selected"] if os.path.exists("q3_a_results.json") else 512
    data = load_data()
    ae = ConvAE(d).to(device)
    ae.load_state_dict(torch.load(f"ckpt/q3_ae{d}.pt", map_location=device))

    Z = {k: encode_all(ae, data[k]).cpu().numpy() for k in ["X_train", "X_val", "X_test"]}
    mu = Z["X_train"].mean(0)
    sd = Z["X_train"].std(0) + 1e-6
    out = {
        "ztr": (Z["X_train"] - mu) / sd,
        "zva": (Z["X_val"] - mu) / sd,
        "zte": (Z["X_test"] - mu) / sd,
        "ytr": data["y_train"].cpu().numpy(),
        "yva": data["y_val"].cpu().numpy(),
        "yte": data["y_test"].cpu().numpy(),
    }
    os.makedirs("ckpt", exist_ok=True)
    np.savez(path, **out)
    return out


def get_subset(ytr, path="q4_subset.npz"):
    # fixed stratified subset, chosen ONCE (before any model selection) and saved
    if os.path.exists(path):
        return np.load(path)["idx"]
    rng = np.random.RandomState(SEED)
    idx = np.concatenate([rng.choice(np.where(ytr == c)[0], N_PER_CLASS, replace=False)
                          for c in range(10)])
    idx = np.sort(idx)
    np.savez(path, idx=idx)
    return idx
