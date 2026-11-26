# q2_ab.py
# Q2(a) clean CNN vs MLP, Q2(b) same two models on pixel-shuffled CIFAR10.
#
# Models are the SAME architectures as Q1(a) (first introduced there):
#   MLP  = MLP([136,136])  ~438k params
#   CNN  = SmallCNN()      ~429k params
# clean condition : same lr that Q1(a) picked on validation (read from q1a_results.json),
#                   retrained here so that we have saved weights for later analysis
# perm condition  : lr is chosen again on validation (same 5 value grid as Q1a),
#                   because the best lr may change when the data changes
# Predictions were written in q2_predictions.md BEFORE running this file.

import json
import os
from cifar_utils import *

q1 = json.load(open("q1a_results.json"))["results"]
LR_MLP = q1["mlp_matched"]["lr"]
LR_CNN = q1["cnn"]["lr"]
ALL_LRS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

os.makedirs("ckpt", exist_ok=True)
data = load_data()
perm_data = transform_data(data, make_perm_fn())

builds = {"mlp": lambda: MLP([136, 136]), "cnn": lambda: SmallCNN()}
results = {}

for cond, cdata in [("clean", data), ("perm", perm_data)]:
    results[cond] = {}
    for mname, build in builds.items():
        print(f"\n=========== {cond} / {mname}")
        if cond == "clean":
            lrs = [LR_MLP if mname == "mlp" else LR_CNN]
        else:
            lrs = ALL_LRS
        r = sweep_and_evaluate(build, cdata, lrs, ckpt=f"ckpt/{cond}_{mname}.pt")
        r["params"] = count_params(build())
        results[cond][mname] = r
        print(mname, cond, r)

with open("q2_ab_results.json", "w") as f:
    json.dump(results, f)

print("\n===== summary (test acc, mean +- std over 3 seeds) =====")
for cond in results:
    for mname, r in results[cond].items():
        print(f"{cond:6s} {mname:4s} params {r['params']} lr {r['lr']} "
              f"val {r['val_acc']:.4f} test(seed0) {r['test_acc']:.4f} "
              f"test mean {r['test_mean']:.4f} +- {r['test_std']:.4f}")
for mname in builds:
    drop = results["clean"][mname]["test_mean"] - results["perm"][mname]["test_mean"]
    print(f"{mname}: drop from clean to shuffled = {drop*100:.2f} points")
