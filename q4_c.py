# q4_c.py
# Q4(c): clustering of the SAME fixed representation (AE-512 codes), labels never used for fitting.
# Candidates: KMeans with k in {10, 20, 30, 50} and a diagonal GMM with k in {10, 20, 30}.
# Fit on the 45,000 TRAINING codes. Choice: highest VALIDATION adjusted Rand index
# (validation labels are used only to choose, never to fit; the label-free silhouette on validation
# is printed too). The chosen model assigns the TEST codes to clusters; test labels are used only
# afterwards for ARI, NMI and the contingency table.
# Comparison with the SVM: a cluster is mapped to the majority class of the TRAINING points in it,
# so that "cluster recall" of a class = share of its test images that fall in clusters mapped to it.

import json
import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from cifar_utils import SEED
from q4_utils import *

codes = get_codes()
ztr, ytr = codes["ztr"], codes["ytr"]
zva, yva = codes["zva"], codes["yva"]
zte, yte = codes["zte"], codes["yte"]

candidates = [("kmeans", k) for k in [10, 20, 30, 50]] + [("gmm", k) for k in [10, 20, 30]]
fitted, table = {}, []
for method, k in candidates:
    print("fitting", method, k, flush=True)
    if method == "kmeans":
        m = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(ztr)
    else:
        m = GaussianMixture(n_components=k, covariance_type="diag", max_iter=30,
                            random_state=SEED).fit(ztr)
    lab_va = m.predict(zva)
    r = {"method": method, "k": k,
         "val_ari": float(adjusted_rand_score(yva, lab_va)),
         "val_nmi": float(normalized_mutual_info_score(yva, lab_va)),
         "val_silhouette": float(silhouette_score(zva, lab_va))}
    table.append(r)
    fitted[(method, k)] = m
    print(r, flush=True)

best = max(table, key=lambda r: r["val_ari"])
print("\nselected on validation ARI:", best)
model = fitted[(best["method"], best["k"])]
K = best["k"]

lab_tr = model.predict(ztr)
lab_te = model.predict(zte)                   # assignment of test points, no test labels used

# ---- test evaluation (labels used only now) ----
test_ari = float(adjusted_rand_score(yte, lab_te))
test_nmi = float(normalized_mutual_info_score(yte, lab_te))
tab = np.zeros((K, 10), dtype=int)
np.add.at(tab, (lab_te, yte), 1)
np.savetxt("q4_c_contingency.csv", tab, fmt="%d", delimiter=",",
           header=",".join(CLASSES), comments="")
print(f"\ntest ARI {test_ari:.4f} | test NMI {test_nmi:.4f}")
print("contingency table (rows = clusters, columns = classes):")
print("cluster " + " ".join(f"{c[:5]:>5s}" for c in CLASSES))
for i in range(K):
    print(f"{i:7d} " + " ".join(f"{v:5d}" for v in tab[i]))

# ---- compare with the SVM ----
svm = joblib.load("ckpt/q4_svm.joblib")
pred_svm = svm.predict(zte)
svm_acc = float((pred_svm == yte).mean())

counts_tr = np.zeros((K, 10), dtype=int)
np.add.at(counts_tr, (lab_tr, ytr), 1)
cluster_class = counts_tr.argmax(1)           # majority TRAIN class of each cluster
pred_cl = cluster_class[lab_te]
cluster_acc = float((pred_cl == yte).mean())
print(f"\nSVM test accuracy {svm_acc:.4f} | cluster-majority 'accuracy' {cluster_acc:.4f}")

svm_recall = np.array([(pred_svm[yte == c] == c).mean() for c in range(10)])
cl_recall = np.array([(pred_cl[yte == c] == c).mean() for c in range(10)])
print(f"\n{'class':11s} {'SVM recall':>10s} {'cluster recall':>14s} {'difference':>10s}")
for c in range(10):
    print(f"{CLASSES[c]:11s} {svm_recall[c]:10.3f} {cl_recall[c]:14.3f} {svm_recall[c]-cl_recall[c]:10.3f}")

# pair confusion: share of the two classes' test images that end up on the wrong side of the pair
pairs_all = [(i, j) for i in range(10) for j in range(i + 1, 10)]
pair_rows = []
for a, b in pairs_all:
    n = (yte == a).sum() + (yte == b).sum()
    svm_c = ((pred_svm[yte == a] == b).sum() + (pred_svm[yte == b] == a).sum()) / n
    cl_c = ((pred_cl[yte == a] == b).sum() + (pred_cl[yte == b] == a).sum()) / n
    pair_rows.append({"pair": f"{CLASSES[a]}-{CLASSES[b]}", "svm_confusion": float(svm_c),
                      "cluster_confusion": float(cl_c), "difference": float(cl_c - svm_c)})
pair_rows.sort(key=lambda r: -abs(r["difference"]))
print("\npairs where the two methods differ most (confusion rate among the pair's test images):")
for r in pair_rows[:5]:
    print(r)

with open("q4_c_results.json", "w") as f:
    json.dump({"candidates": table, "selected": best, "test_ari": test_ari, "test_nmi": test_nmi,
               "svm_test_acc": svm_acc, "cluster_majority_acc": cluster_acc,
               "per_class": [{"class": CLASSES[c], "svm_recall": float(svm_recall[c]),
                              "cluster_recall": float(cl_recall[c])} for c in range(10)],
               "top_pair_differences": pair_rows[:10],
               "cluster_to_class_from_train": cluster_class.tolist()}, f)
