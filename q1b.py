# q1b.py
# Q1(b): an MLP with enough capacity to memorise examples that should not generalise.
#
# Big MLP, constant lr, no weight decay, no dropout (nothing stops memorisation).
# Noise rates: 0.0 (control), 0.3 (30% of train labels wrong), 1.0 (all labels wrong).
# Only TRAINING labels are changed. Validation and test labels stay clean.
#
# Logged every epoch:
#   clean_part_acc_given : accuracy on train examples with correct labels
#   noisy_part_acc_given : accuracy on the mislabelled examples against the WRONG label
#                          (going up = memorising)
#   noisy_part_acc_true  : accuracy on those same examples against their REAL label
#                          (high early, then falling = structure first, memorisation later)
#   val_acc              : clean validation accuracy
# To keep it fast the clean / noisy parts use at most 5000 examples each.

import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from cifar_utils import *

EPOCHS = 80
HIDDEN = [1024, 1024, 1024]
NOISE_RATES = [0.0, 0.3, 1.0]
LR = 1e-3

data = load_data()
X_train, y_true = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
n = len(y_true)

all_results = {}

for p in NOISE_RATES:
    print("\n=== noise rate", p)
    rng = np.random.RandomState(SEED + int(p * 100))
    noisy = np.sort(rng.choice(n, int(p * n), replace=False))
    clean = np.setdiff1d(np.arange(n), noisy)

    y_new = y_true.clone()
    if len(noisy) > 0:
        ni = torch.tensor(noisy, device=device)
        shift = torch.tensor(rng.randint(1, 10, len(noisy)), device=device)
        y_new[ni] = (y_true[ni] + shift) % 10     # always a different label

    extra = {}
    if len(clean) > 0:
        ci = torch.tensor(clean[:5000], device=device)
        extra["clean_part"] = (X_train[ci], y_new[ci], y_true[ci])
    if len(noisy) > 0:
        ni5 = torch.tensor(noisy[:5000], device=device)
        extra["noisy_part"] = (X_train[ni5], y_new[ni5], y_true[ni5])

    set_seed()
    model = MLP(HIDDEN)
    print("params:", count_params(model))
    hist = train_model(model, X_train, y_new, X_val, y_val,
                       epochs=EPOCHS, lr=LR, extra_evals=extra, keep_final=True)

    # test only at the end: once for best-val epoch, once for the last epoch
    test_best = accuracy(model, data["X_test"], data["y_test"])
    model.load_state_dict(hist.pop("final_state"))
    test_final = accuracy(model, data["X_test"], data["y_test"])
    print("test acc best-val epoch:", test_best, "| final epoch:", test_final)

    hist["params"] = count_params(model)
    hist["noise_rate"] = p
    hist["test_acc_best_val_epoch"] = test_best
    hist["test_acc_final_epoch"] = test_final
    all_results[str(p)] = hist

with open("q1b_results.json", "w") as f:
    json.dump(all_results, f)

# ---- plot: one panel per noise rate ----
ep = np.arange(1, EPOCHS + 1)
fig, axes = plt.subplots(1, len(NOISE_RATES), figsize=(5 * len(NOISE_RATES), 4), sharey=True)
for ax, p in zip(axes, NOISE_RATES):
    h = all_results[str(p)]
    ax.plot(ep, h["val_acc"], label="val acc")
    if "clean_part_acc_given" in h:
        ax.plot(ep, h["clean_part_acc_given"], label="train clean part")
    if "noisy_part_acc_given" in h:
        ax.plot(ep, h["noisy_part_acc_given"], label="noisy part vs wrong label")
        ax.plot(ep, h["noisy_part_acc_true"], label="noisy part vs true label")
    ax.axvline(h["best_epoch"] + 1, color="gray", ls=":")
    ax.set_title(f"noise rate {p}")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=7)
plt.tight_layout()
plt.savefig("q1b_memorisation.png", dpi=200)
