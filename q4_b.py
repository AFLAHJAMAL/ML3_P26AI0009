# q4_b.py
# Q4(b): difficult class pairs for the selected SVM (from q4_a.py).
# 1) pick the 3 class pairs with the most test confusions (a->b plus b->a)
# 2) for each pair look at
#      - training support vectors of that pair (from dual_coef_; the ones that are
#        most on the wrong side of the pair's boundary)
#      - the test images closest to the pair's decision boundary (smallest |score|)
# 3) numbers that connect this to the errors and to the geometry of the representation:
#      pair accuracy, how many test points sit inside the margin, and a separation measure:
#      distance between class centres / typical spread (computed on the training subset)

import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from cifar_utils import load_data
from ae_utils import to_image
from q4_utils import *

model = joblib.load("ckpt/q4_svm.joblib")
codes = get_codes()
sub = get_subset(codes["ytr"])
zs, ys = codes["ztr"][sub], codes["ytr"][sub]
zte, yte = codes["zte"], codes["yte"]
data = load_data()                       # only for showing the images

pred = model.predict(zte)
conf = np.zeros((10, 10), dtype=int)
for t, p in zip(yte, pred):
    conf[t, p] += 1
print("test accuracy:", (pred == yte).mean())

# ---- the 3 hardest pairs ----
pairs_all = [(i, j) for i in range(10) for j in range(i + 1, 10)]
pair_conf = {p: conf[p[0], p[1]] + conf[p[1], p[0]] for p in pairs_all}
hard = sorted(pairs_all, key=lambda p: -pair_conf[p])[:3]
print("hardest pairs:", [(CLASSES[a], CLASSES[b], pair_conf[(a, b)]) for a, b in hard])

dec_test = model.decision_function(zte)          # (n, 45) pairwise scores, same order as pairs_all

# ---- geometry: separation between class centres relative to spread (training subset) ----
cent = np.stack([zs[ys == c].mean(0) for c in range(10)])
radius = np.array([np.sqrt(((zs[ys == c] - cent[c]) ** 2).sum(1).mean()) for c in range(10)])
sep = {p: np.linalg.norm(cent[p[0]] - cent[p[1]]) / np.sqrt((radius[p[0]] ** 2 + radius[p[1]] ** 2) / 2)
       for p in pairs_all}
sep_rank = {p: r + 1 for r, p in enumerate(sorted(pairs_all, key=lambda q: sep[q]))}   # 1 = closest

starts = np.concatenate([[0], np.cumsum(model.n_support_)])
out = {}

for (a, b) in hard:
    idx = pairs_all.index((a, b))
    s = dec_test[:, idx].copy()
    # make the sign mean "positive = class a" (checked on the data, not assumed)
    flipped = s[yte == a].mean() < s[yte == b].mean()
    if flipped:
        s = -s
    in_pair = np.where((yte == a) | (yte == b))[0]
    s_pair = s[in_pair]
    correct_pair = np.where(yte[in_pair] == a, s_pair > 0, s_pair < 0)

    # training support vectors of this pair (coefficient of the (a,b) classifier is not zero)
    pos_a = np.arange(starts[a], starts[a + 1])
    pos_b = np.arange(starts[b], starts[b + 1])
    coef_a = model.dual_coef_[b - 1, pos_a]      # classifier (a,b), a<b, SVs of class a
    coef_b = model.dual_coef_[a, pos_b]          # classifier (a,b), SVs of class b
    sv_a = pos_a[coef_a != 0]
    sv_b = pos_b[coef_b != 0]
    bound = lambda c: int((np.abs(c) >= model.C * (1 - 1e-6)).sum())

    # their scores for this pair (same orientation) -> most wrong-side ones first
    def sv_scores(pos):
        local = model.support_[pos]
        sc = model.decision_function(zs[local])[:, idx]
        return local, (-sc if flipped else sc)
    loc_a, sc_a = sv_scores(sv_a)
    loc_b, sc_b = sv_scores(sv_b)
    show_a = np.argsort(sc_a)[:6]               # class a SVs with the lowest score (wrong side)
    show_b = np.argsort(-sc_b)[:6]              # class b SVs with the highest score (wrong side)

    near = in_pair[np.argsort(np.abs(s_pair))[:8]]   # test images closest to the boundary

    out[f"{CLASSES[a]}-{CLASSES[b]}"] = {
        "test_confusions_a_to_b": int(conf[a, b]), "test_confusions_b_to_a": int(conf[b, a]),
        "pair_accuracy": float(correct_pair.mean()),
        "n_test_in_pair": int(len(in_pair)),
        "test_inside_margin_abs_score_lt_1": int((np.abs(s_pair) < 1).sum()),
        "test_errors_inside_margin": int(((np.abs(s_pair) < 1) & ~correct_pair).sum()),
        "test_errors_total_pair": int((~correct_pair).sum()),
        "n_pair_support_vectors": [int(len(sv_a)), int(len(sv_b))],
        "n_bound_support_vectors": [bound(coef_a[coef_a != 0]), bound(coef_b[coef_b != 0])],
        "pair_sv_wrong_side_fraction": [float((sc_a < 0).mean()), float((sc_b > 0).mean())],
        "centre_separation": float(sep[(a, b)]),
        "separation_rank_among_45_pairs": int(sep_rank[(a, b)]),
        "sign_flipped": bool(flipped),
    }
    print(CLASSES[a], CLASSES[b], out[f"{CLASSES[a]}-{CLASSES[b]}"], flush=True)

    # ---- figure: rows = SVs of a, SVs of b, test images nearest the boundary ----
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for ax in axes.ravel():
        ax.axis("off")
    for k, i in enumerate(show_a):
        axes[0, k].imshow(to_image(data["X_train"][int(sub[loc_a[i]])]))
        axes[0, k].set_title(f"{sc_a[i]:.2f}", fontsize=7)
    for k, i in enumerate(show_b):
        axes[1, k].imshow(to_image(data["X_train"][int(sub[loc_b[i]])]))
        axes[1, k].set_title(f"{sc_b[i]:.2f}", fontsize=7)
    for k, i in enumerate(near):
        axes[2, k].imshow(to_image(data["X_test"][int(i)]))
        axes[2, k].set_title(f"{CLASSES[yte[i]][:5]}->{CLASSES[pred[i]][:5]}\n{s[i]:.2f}", fontsize=7)
    axes[0, 0].text(-0.1, 1.35, f"training SVs of {CLASSES[a]} (score for '{CLASSES[a]}' side; negative = wrong side)",
                    transform=axes[0, 0].transAxes, fontsize=8)
    axes[1, 0].text(-0.1, 1.35, f"training SVs of {CLASSES[b]} (positive score = wrong side)",
                    transform=axes[1, 0].transAxes, fontsize=8)
    axes[2, 0].text(-0.1, 1.45, "test images closest to the boundary (true->predicted, score)",
                    transform=axes[2, 0].transAxes, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"q4b_pair_{CLASSES[a]}_{CLASSES[b]}.png", dpi=200)
    plt.close()

with open("q4_b_results.json", "w") as f:
    json.dump({"confusion_matrix": conf.tolist(), "pairs": out}, f)
print("\nseparation (centre distance / spread) of the 3 pairs vs all 45:")
print("most separated pair:", max(pairs_all, key=lambda p: sep[p]), round(max(sep.values()), 2),
      "| least separated:", min(pairs_all, key=lambda p: sep[p]), round(min(sep.values()), 2))
