# q2_c.py
# Q2(c): two explanations for why the CNN beats the MLP:
#   H_shape : the CNN is better because it uses fine local shape / texture
#   H_colour: the CNN is better because it uses colour / coarse layout better
# Experiment: retrain BOTH models on two modified versions of CIFAR10
#   gray : colour removed, fine detail kept
#   blur : colour kept, fine detail removed (32x32 -> 4x4 -> 32x32)
# The same transform is applied to train, val and test images.
# Decision rule and predictions are in q2_predictions.md (written before running).
# Afterwards: error + confidence analysis on the TEST set.

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from cifar_utils import *

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

q1 = json.load(open("q1a_results.json"))["results"]
BASE_LR = {"mlp": q1["mlp_matched"]["lr"], "cnn": q1["cnn"]["lr"]}

data = load_data()
conds = {
    "clean": data,
    "gray": transform_data(data, gray_fn),
    "blur": transform_data(data, blur_fn),
}
builds = {"mlp": lambda: MLP([136, 136]), "cnn": lambda: SmallCNN()}

results = {}
for cond in ["gray", "blur"]:
    results[cond] = {}
    for mname, build in builds.items():
        print(f"\n=========== {cond} / {mname}")
        b = BASE_LR[mname]
        lrs = [round(b / 3, 6), b, round(b * 3, 6)]    # small grid around the Q1 choice
        r = sweep_and_evaluate(build, conds[cond], lrs, ckpt=f"ckpt/{cond}_{mname}.pt")
        r["params"] = count_params(build())
        results[cond][mname] = r
        print(mname, cond, r)


# ---------- error and confidence analysis on the TEST set ----------
def analyse(model, X, y):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), 1000):
            probs.append(torch.softmax(model(X[i:i + 1000]), 1))
    probs = torch.cat(probs)
    conf, pred = probs.max(1)
    correct = pred == y
    return {
        "acc": correct.float().mean().item(),
        "mean_conf": conf.mean().item(),
        "conf_correct": conf[correct].mean().item(),
        "conf_wrong": conf[~correct].mean().item(),
        "confident_wrong_frac": ((conf > 0.9) & ~correct).float().mean().item(),
        "per_class_acc": [(pred[y == c] == c).float().mean().item() for c in range(10)],
    }, pred.cpu().numpy(), correct.cpu().numpy()


analysis, preds, rights = {}, {}, {}
y_test = data["y_test"]
for mname, build in builds.items():
    for cond in ["clean", "gray", "blur"]:
        model = build().to(device)
        model.load_state_dict(torch.load(f"ckpt/{cond}_{mname}.pt"))
        a, p, c = analyse(model, conds[cond]["X_test"], y_test)
        analysis[f"{mname}_{cond}"] = a
        preds[f"{mname}_{cond}"], rights[f"{mname}_{cond}"] = p, c
        print(f"{mname:4s} {cond:5s} test acc {a['acc']:.4f} | mean conf {a['mean_conf']:.3f} "
              f"| conf correct {a['conf_correct']:.3f} | conf wrong {a['conf_wrong']:.3f} "
              f"| confident&wrong {a['confident_wrong_frac']:.3f}")

# which test images does the CNN get right in one condition but wrong in another
agree = {}
for other in ["gray", "blur"]:
    a, b = rights["cnn_clean"], rights[f"cnn_{other}"]
    agree[f"clean_vs_{other}"] = {
        "both_right": int((a & b).sum()), "only_clean_right": int((a & ~b).sum()),
        f"only_{other}_right": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum()),
    }
    print("CNN clean vs", other, agree[f"clean_vs_{other}"])

# per class accuracy of the CNN
print("\nCNN per-class test accuracy")
for i, c in enumerate(CLASSES):
    print(f"{c:11s}", " ".join(f"{cond}:{analysis[f'cnn_{cond}']['per_class_acc'][i]:.3f}"
                               for cond in ["clean", "gray", "blur"]))

with open("q2_c_results.json", "w") as f:
    json.dump({"training": results, "analysis": analysis, "agreement": agree}, f)

# summary table
print("\n===== summary (test acc, mean +- std over 3 seeds) =====")
for cond in results:
    for mname, r in results[cond].items():
        print(f"{cond:5s} {mname:4s} lr {r['lr']} val {r['val_acc']:.4f} "
              f"test mean {r['test_mean']:.4f} +- {r['test_std']:.4f}")

# ---------- figure ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
x = np.arange(10)
for k, cond in enumerate(["clean", "gray", "blur"]):
    axes[0].bar(x + 0.27 * (k - 1), analysis[f"cnn_{cond}"]["per_class_acc"], 0.27, label=cond)
axes[0].set_xticks(x)
axes[0].set_xticklabels(CLASSES, rotation=45, ha="right")
axes[0].set_title("CNN per-class test accuracy")
axes[0].legend()

for k, cond in enumerate(["clean", "gray", "blur"]):
    a = analysis[f"cnn_{cond}"]
    axes[1].bar([k - 0.2, k + 0.2], [a["conf_correct"], a["conf_wrong"]], 0.4,
                color=["tab:green", "tab:red"])
axes[1].set_xticks([0, 1, 2])
axes[1].set_xticklabels(["clean", "gray", "blur"])
axes[1].set_title("CNN mean confidence: correct (green) vs wrong (red)")
plt.tight_layout()
plt.savefig("q2c_analysis.png", dpi=200)
