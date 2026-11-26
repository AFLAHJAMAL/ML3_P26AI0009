# q4_a.py
# Q4(a): effect of C and of the kernel on an SVM, on the fixed AE-512 representation.
# - training set = fixed stratified subset (1000 images per class), chosen once in q4_utils.get_subset
#   and used for EVERY SVM here
# - validation = the full 5000 validation images
# - C in {0.01, 0.1, 1, 10, 100} (4 orders of magnitude), kernels: linear, rbf, poly (degree 3)
# - gamma is left at sklearn's 'scale' for rbf and poly (not tuned), poly uses degree 3, coef0 = 0
# - for every setting: train acc, val acc, fraction of training points that are support vectors
# - choose (C, kernel) with the best VALIDATION accuracy, then evaluate on the test set ONCE.

import json
import os
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from q4_utils import *

CS = [0.01, 0.1, 1, 10, 100]
KERNELS = ["linear", "rbf", "poly"]

os.makedirs("ckpt", exist_ok=True)
codes = get_codes()
sub = get_subset(codes["ytr"])
Xs, ys = codes["ztr"][sub], codes["ytr"][sub]
Xva, yva = codes["zva"], codes["yva"]
print("SVM training subset:", Xs.shape, "| validation:", Xva.shape)

rows = []
best, best_model = None, None
for kernel in KERNELS:
    for C in CS:
        t0 = time.time()
        # decision_function_shape="ovo" keeps the pairwise scores that q4_b.py needs
        svm = SVC(C=C, kernel=kernel, gamma="scale", decision_function_shape="ovo", cache_size=1000)
        svm.fit(Xs, ys)
        row = {
            "kernel": kernel, "C": C,
            "train_acc": float((svm.predict(Xs) == ys).mean()),
            "val_acc": float((svm.predict(Xva) == yva).mean()),
            "sv_fraction": float(len(svm.support_) / len(ys)),
            "fit_seconds": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(row, flush=True)
        if best is None or row["val_acc"] > best["val_acc"]:
            best, best_model = row, svm

print("\nselected on validation:", best)
test_acc = float((best_model.predict(codes["zte"]) == codes["yte"]).mean())   # test used once
print("test accuracy of the selected SVM:", test_acc)

joblib.dump(best_model, "ckpt/q4_svm.joblib")
with open("q4_a_results.json", "w") as f:
    json.dump({"n_train_subset": int(len(ys)), "rows": rows, "selected": best,
               "test_acc": test_acc}, f)

# ---- plot: validation accuracy and support vector fraction versus C, one panel per kernel ----
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, kernel in zip(axes, KERNELS):
    r = [x for x in rows if x["kernel"] == kernel]
    ax.plot([x["C"] for x in r], [x["val_acc"] for x in r], "o-", color="tab:blue", label="val acc")
    ax.plot([x["C"] for x in r], [x["train_acc"] for x in r], "o--", color="tab:blue", alpha=0.5,
            label="train acc")
    ax.set_xscale("log")
    ax.set_xlabel("C")
    ax.set_ylabel("accuracy")
    ax.set_title(kernel)
    ax2 = ax.twinx()
    ax2.plot([x["C"] for x in r], [x["sv_fraction"] for x in r], "s-", color="tab:red", label="SV fraction")
    ax2.set_ylabel("support vector fraction", color="tab:red")
    ax2.set_ylim(0, 1.05)
    if kernel == KERNELS[0]:
        ax.legend(loc="center left", fontsize=7)
        ax2.legend(loc="center right", fontsize=7)
plt.tight_layout()
plt.savefig("q4a_sweep.png", dpi=200)

print("\n===== table =====")
print(f"{'kernel':7s} {'C':>7s} {'train':>7s} {'val':>7s} {'SV frac':>8s}")
for x in rows:
    print(f"{x['kernel']:7s} {x['C']:7g} {x['train_acc']:7.4f} {x['val_acc']:7.4f} {x['sv_fraction']:8.4f}")
