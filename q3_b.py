# q3_b.py
# Q3(b): does denoising give the classifier back what it needs?
# Corruption: gaussian noise, std SIGMA (in normalised units). Reconstruction can help here because
# noise is independent of the image content, so an autoencoder can learn to remove it.
# Denoising AE: same architecture as the selected clean AE, input = clean + fresh noise each batch,
# target = clean image, NO labels.
# Fixed classifier: the clean SmallCNN (seed 0) saved by q2_ab.py in ckpt/clean_cnn.pt.
# Its weights are never changed here.
# One fixed noisy copy of the test set is used for every comparison.
#
# How I decide "recovered" (decided before looking at the numbers):
#   recovered fraction = (acc[DAE(noisy)] - acc[noisy]) / (acc[clean] - acc[noisy])
#   and as a second view the same fraction relative to the best the bottleneck can give,
#   acc[DAE(clean)] (clean images passed through the DAE), because any AE also blurs the image.

import json
import matplotlib.pyplot as plt
from cifar_utils import *
from ae_utils import *

EPOCHS = 30
res = json.load(open("q3_a_results.json"))
sel = res["selected"]
data = load_data()
X_test, y_test = data["X_test"], data["y_test"]

# clean autoencoder from (a)
ae = ConvAE(sel).to(device)
ae.load_state_dict(torch.load(f"ckpt/q3_ae{sel}.pt"))

# denoising autoencoder
print("=========== training denoising AE, bottleneck", sel, "sigma", SIGMA)
set_seed()
dae = ConvAE(sel)
hist = train_ae(dae, data["X_train"], data["X_val"], epochs=EPOCHS, sigma=SIGMA)
torch.save(dae.state_dict(), f"ckpt/q3_dae{sel}.pt")

# fixed classifier
clf = SmallCNN().to(device)
clf.load_state_dict(torch.load("ckpt/clean_cnn.pt"))
clf.eval()
for p in clf.parameters():
    p.requires_grad = False

X_noisy = add_noise(X_test, SIGMA, make_gen(SEED + 200))

conditions = {
    "clean": X_test,
    "noisy": X_noisy,
    "AE(noisy)": reconstruct(ae, X_noisy),
    "DAE(noisy)": reconstruct(dae, X_noisy),
    "AE(clean)": reconstruct(ae, X_test),       # reference: cost of the bottleneck alone
    "DAE(clean)": reconstruct(dae, X_test),     # reference
}

out = {}
for name, X in conditions.items():
    probs = predict_probs(clf, X)
    conf, pred = probs.max(1)
    correct = pred == y_test
    out[name] = {
        "cnn_test_acc": correct.float().mean().item(),
        "mean_conf": conf.mean().item(),
        "mse_to_clean": mse(X, X_test),
        "per_class_acc": [(pred[y_test == c] == c).float().mean().item() for c in range(10)],
    }
    print(f"{name:11s} CNN acc {out[name]['cnn_test_acc']:.4f} | conf {out[name]['mean_conf']:.3f} "
          f"| mse to clean {out[name]['mse_to_clean']:.4f}")

a = {k: v["cnn_test_acc"] for k, v in out.items()}
rec1 = (a["DAE(noisy)"] - a["noisy"]) / (a["clean"] - a["noisy"])
rec2 = (a["DAE(noisy)"] - a["noisy"]) / (a["DAE(clean)"] - a["noisy"])
print(f"\nrecovered fraction vs clean accuracy: {rec1:.3f}")
print(f"recovered fraction vs DAE(clean) ceiling: {rec2:.3f}")

with open("q3_b_results.json", "w") as f:
    json.dump({"selected_bottleneck": sel, "sigma": SIGMA, "dae_val_mse": hist["best_val_mse"],
               "dae_best_epoch": hist["best_epoch"], "conditions": out,
               "recovered_vs_clean": rec1, "recovered_vs_dae_clean": rec2,
               "dae_train_mse": hist["train_mse"], "dae_val_mse_curve": hist["val_mse"]}, f)

# picture: rows = clean, noisy, AE(noisy), DAE(noisy)
rows = ["clean", "noisy", "AE(noisy)", "DAE(noisy)"]
fig, axes = plt.subplots(len(rows), 8, figsize=(12, 6.2))
for r, name in enumerate(rows):
    for c in range(8):
        axes[r, c].imshow(to_image(conditions[name][c]))
        axes[r, c].axis("off")
    axes[r, 0].set_title(name, fontsize=8, loc="left")
plt.tight_layout()
plt.savefig("q3b_examples.png", dpi=200)
