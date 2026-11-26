# q1a.py
# Q1(a): why does an MLP do badly on CIFAR10?
#
# Reason I picked: an MLP has no spatial structure built in (no local filters,
# no weight sharing), it sees the image as a flat vector.
# Other plausible reasons: (1) not enough capacity, (2) bad optimisation / bad lr,
#                          (3) no translation robustness (can be faked with augmentation)
#
# Models (all trained the same way: Adam, same epochs, same seed):
#   mlp_matched : about the same number of params as the CNN
#   mlp_wide    : about 5x the params of the CNN  -> tests the capacity idea
#   cnn
# Extra control: mlp_matched + augmentation (flip + shift)
#   -> gives the MLP some translation robustness through the DATA, not the architecture
# For every model the learning rate is chosen on the VALIDATION set only.
# Then 2 more seeds for the matched MLP and the CNN to see how much results move.

import json
import numpy as np
import matplotlib.pyplot as plt
from cifar_utils import *

EPOCHS = 30
LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
# if the best lr is the first or last one in this list the grid is too small,
# the script prints a warning

data = load_data()

models = {
    "mlp_matched": lambda: MLP([136, 136]),
    "mlp_wide": lambda: MLP([512, 512, 512]),
    "cnn": lambda: SmallCNN(),
}


def train_one(build, lr, seed, aug=False):
    set_seed(seed)
    model = build()
    hist = train_model(model, data["X_train"], data["y_train"],
                       data["X_val"], data["y_val"],
                       epochs=EPOCHS, lr=lr, aug=aug)
    return model, hist


results = {}
histories = {}

for name, build in models.items():
    print("\n=== model:", name)
    best = None
    sweep = {}
    for lr in LRS:
        print("--- lr", lr)
        model, hist = train_one(build, lr, SEED)
        val = max(hist["val_acc"])
        sweep[str(lr)] = val
        if best is None or val > best["val"]:
            best = {"model": model, "hist": hist, "val": val, "lr": lr}

    if best["lr"] in (LRS[0], LRS[-1]):
        print("WARNING:", name, "best lr is at the edge of the grid, extend the grid")

    model, hist = best["model"], best["hist"]
    test_acc = accuracy(model, data["X_test"], data["y_test"])   # only after lr is fixed
    results[name] = {
        "params": count_params(model),
        "lr": best["lr"],
        "lr_sweep_val_acc": sweep,
        "best_epoch": hist["best_epoch"] + 1,
        "train_acc_at_best_epoch": hist["train_acc"][hist["best_epoch"]],
        "final_train_acc": hist["train_acc"][-1],
        "best_val_acc": best["val"],
        "test_acc": test_acc,
        "build": name,
    }
    histories[name] = hist
    print(name, results[name])

# ---- augmentation control for the matched MLP ----
print("\n=== mlp_matched + augmentation")
lr = results["mlp_matched"]["lr"]
model, hist = train_one(models["mlp_matched"], lr, SEED, aug=True)
results["mlp_matched+aug"] = {
    "params": count_params(model),
    "lr": lr,
    "best_epoch": hist["best_epoch"] + 1,
    "best_val_acc": max(hist["val_acc"]),
    "final_train_acc": hist["train_acc"][-1],
    "test_acc": accuracy(model, data["X_test"], data["y_test"]),
}
histories["mlp_matched+aug"] = hist

# ---- two more seeds for matched MLP and CNN (same lr as selected) ----
for name in ["mlp_matched", "cnn"]:
    tests = [results[name]["test_acc"]]
    vals = [results[name]["best_val_acc"]]
    for extra_seed in [1, 2]:
        print("\n=== seed repeat:", name, extra_seed)
        model, hist = train_one(models[name], results[name]["lr"], SEED + extra_seed)
        vals.append(max(hist["val_acc"]))
        tests.append(accuracy(model, data["X_test"], data["y_test"]))
    results[name]["seed_val_accs"] = vals
    results[name]["seed_test_accs"] = tests
    results[name]["test_mean"] = float(np.mean(tests))
    results[name]["test_std"] = float(np.std(tests))

with open("q1a_results.json", "w") as f:
    json.dump({"results": results, "histories": histories}, f)

# ---- plots ----
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, h in histories.items():
    axes[0].plot(h["train_acc"], label=name)
    axes[1].plot(h["val_acc"], label=name)
axes[0].set_title("train accuracy")
axes[1].set_title("validation accuracy")
for a in axes:
    a.set_xlabel("epoch")
    a.legend()
plt.tight_layout()
plt.savefig("q1a_curves.png", dpi=200)

print("\n===== summary =====")
for name, r in results.items():
    print(name, "| params", r["params"], "| lr", r["lr"],
          "| val", round(r["best_val_acc"], 4), "| test", round(r["test_acc"], 4))
