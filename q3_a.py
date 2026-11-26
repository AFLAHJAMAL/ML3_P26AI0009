# q3_a.py
# Q3(a): three convolutional autoencoders that differ ONLY in the bottleneck size d.
# d = 32, 128, 512  (compression 96x, 24x, 6x). Everything else is identical:
# same conv layers, Adam lr 1e-3, batch 128, 30 epochs, same seed, MSE loss, no labels.
# Selection: lowest VALIDATION reconstruction MSE (MSE is in normalised units).
# Test MSE is computed only after the model is chosen.

import json
import os
import matplotlib.pyplot as plt
from cifar_utils import *
from ae_utils import *

EPOCHS = 30
os.makedirs("ckpt", exist_ok=True)
data = load_data()

results, hists = {}, {}
aes = {}
for d in BOTTLENECKS:
    print(f"\n=========== autoencoder, bottleneck {d}")
    set_seed()
    ae = ConvAE(d)
    hist = train_ae(ae, data["X_train"], data["X_val"], epochs=EPOCHS)
    torch.save(ae.state_dict(), f"ckpt/q3_ae{d}.pt")
    aes[d] = ae
    hists[d] = hist
    results[str(d)] = {
        "bottleneck": d,
        "params": count_params(ae),
        "val_mse": hist["best_val_mse"],
        "best_epoch": hist["best_epoch"],
    }

selected = min(BOTTLENECKS, key=lambda d: results[str(d)]["val_mse"])
print("\nselected bottleneck (lowest validation MSE):", selected)

# test MSE only now, after the choice was made on validation
for d in BOTTLENECKS:
    results[str(d)]["test_mse"] = mse(reconstruct(aes[d], data["X_test"]), data["X_test"])

with open("q3_a_results.json", "w") as f:
    json.dump({"results": results, "selected": selected,
               "train_mse_curves": {str(d): hists[d]["train_mse"] for d in hists},
               "val_mse_curves": {str(d): hists[d]["val_mse"] for d in hists}}, f)

plt.figure(figsize=(5, 4))
for d in BOTTLENECKS:
    plt.plot(range(1, EPOCHS + 1), hists[d]["val_mse"], label=f"d={d} (val)")
    plt.plot(range(1, EPOCHS + 1), hists[d]["train_mse"], "--", label=f"d={d} (train)")
plt.xlabel("epoch")
plt.ylabel("reconstruction MSE")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("q3a_curves.png", dpi=200)

print("\n===== summary =====")
for d in BOTTLENECKS:
    r = results[str(d)]
    print(f"d={d:4d} params {r['params']:8d} val mse {r['val_mse']:.4f} "
          f"(best epoch {r['best_epoch']}) test mse {r['test_mse']:.4f}")
print("selected:", selected, "-> test MSE", round(results[str(selected)]["test_mse"], 4))
