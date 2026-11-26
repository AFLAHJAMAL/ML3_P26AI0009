# q3_c.py
# Q3(c): how much class information is in the frozen codes (no fine tuning of the encoders)?
# Representations: the three clean AEs from (a) and the denoising AE from (b)
# (codes are computed from CLEAN images). Raw pixels are a reference.
# Probes: (1) linear classifier, (2) k nearest neighbours. Hyper-parameters chosen on validation.
# Then compare with reconstruction quality (test MSE).

import json
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from cifar_utils import *
from ae_utils import *

res = json.load(open("q3_a_results.json"))
sel = res["selected"]
data = load_data()
ytr, yva, yte = data["y_train"], data["y_val"], data["y_test"]
X_noisy = add_noise(data["X_test"], SIGMA, make_gen(SEED + 200))   # same noisy copy as q3_b

models = {}
for d in BOTTLENECKS:
    m = ConvAE(d).to(device)
    m.load_state_dict(torch.load(f"ckpt/q3_ae{d}.pt"))
    models[f"AE-{d}"] = m
dae = ConvAE(sel).to(device)
dae.load_state_dict(torch.load(f"ckpt/q3_dae{sel}.pt"))
models[f"DAE-{sel}"] = dae

results = {}

# reference: raw pixels
flat = {k: data[k].flatten(1) for k in ["X_train", "X_val", "X_test"]}
results["raw pixels"] = {
    "dim": 3072,
    "linear": linear_probe(flat["X_train"], ytr, flat["X_val"], yva, flat["X_test"], yte),
    "knn": knn_probe(flat["X_train"], ytr, flat["X_val"], yva, flat["X_test"], yte),
}
print("raw pixels", results["raw pixels"])

for name, ae in models.items():
    Z = {k: encode_all(ae, data[k]) for k in ["X_train", "X_val", "X_test"]}
    results[name] = {
        "dim": ae.d,
        "test_mse_clean_input": mse(reconstruct(ae, data["X_test"]), data["X_test"]),
        "linear": linear_probe(Z["X_train"], ytr, Z["X_val"], yva, Z["X_test"], yte),
        "knn": knn_probe(Z["X_train"], ytr, Z["X_val"], yva, Z["X_test"], yte),
    }
    if name.startswith("DAE"):
        # what the DAE was trained for: noisy input -> clean target
        results[name]["test_mse_noisy_to_clean"] = mse(reconstruct(ae, X_noisy), data["X_test"])
    print(name, results[name])

# do reconstruction quality and class information agree? (only the 3 clean AEs, same training)
names = [f"AE-{d}" for d in BOTTLENECKS]
mses = [results[n]["test_mse_clean_input"] for n in names]
lin = [results[n]["linear"]["test_acc"] for n in names]
knn = [results[n]["knn"]["test_acc"] for n in names]
rho_lin = spearmanr(mses, lin).correlation
rho_knn = spearmanr(mses, knn).correlation
print("\nSpearman(test MSE, linear acc) over the 3 clean AEs:", rho_lin)
print("Spearman(test MSE, kNN acc)    over the 3 clean AEs:", rho_knn)
print("(only 3 points, so look at the ordering, not at the correlation value)")

with open("q3_c_results.json", "w") as f:
    json.dump({"results": results, "spearman_mse_vs_linear": rho_lin, "spearman_mse_vs_knn": rho_knn}, f)

print("\n===== summary (test set) =====")
print(f"{'representation':12s} {'dim':>5s} {'test mse':>9s} {'linear':>8s} {'kNN':>8s}")
for name, r in results.items():
    mse_txt = f"{r['test_mse_clean_input']:.4f}" if "test_mse_clean_input" in r else "   -"
    print(f"{name:12s} {r['dim']:5d} {mse_txt:>9s} {r['linear']['test_acc']:8.4f} {r['knn']['test_acc']:8.4f}")

# figure: reconstruction error vs class information
plt.figure(figsize=(5, 4))
for name in names + [f"DAE-{sel}"]:
    r = results[name]
    plt.scatter(r["test_mse_clean_input"], r["linear"]["test_acc"], marker="o", label=f"{name} linear")
    plt.scatter(r["test_mse_clean_input"], r["knn"]["test_acc"], marker="x", label=f"{name} kNN")
plt.xlabel("test reconstruction MSE (clean input)")
plt.ylabel("test accuracy of probe")
plt.legend(fontsize=6)
plt.tight_layout()
plt.savefig("q3c_mse_vs_probe.png", dpi=200)
