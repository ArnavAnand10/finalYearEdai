"""Step 5 exploration: cluster pressure sensors by correlation of residuals; check spatial coherence."""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import silhouette_score
from app.config import PROJECT_ROOT, RAW_DIR

f18 = pd.read_pickle(PROJECT_ROOT / "data/processed/features_2018.pkl")
f19 = pd.read_pickle(PROJECT_ROOT / "data/processed/features_2019.pkl")
sens = [c[len("res1h_"):] for c in f18.columns if c.startswith("res1h_n")]
sens = [s for s in sens if s.startswith("n")]
R18 = f18[[f"res1h_{s}" for s in sens]].dropna(); R18.columns = sens
R19 = f19[[f"res1h_{s}" for s in sens]].dropna(); R19.columns = sens

# coordinates from the network file
coords = {}
sec = None
for line in (RAW_DIR / "L-TOWN.inp").read_text(errors="ignore").splitlines():
    if line.startswith("["): sec = line.strip(); continue
    if sec == "[COORDINATES]" and line.strip() and not line.startswith(";"):
        p = line.split(); coords[p[0]] = (float(p[1]), float(p[2]))
xy = pd.DataFrame({s: coords[s] for s in sens if s in coords}, index=["x","y"]).T
print("sensors:", len(sens), "with coordinates:", len(xy))

C = R18.corr()
print(f"residual correlation: mean {C.values[np.triu_indices(len(C),1)].mean():.3f}, min {C.values.min():.3f}")
D = 1 - C.values; np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="average")
dist_xy = np.sqrt(((xy.values[:,None,:]-xy.values[None,:,:])**2).sum(-1))
all_mean = dist_xy[np.triu_indices(len(xy),1)].mean()

print(f"\n k | silhouette | sizes | within-zone mean dist / overall | stability 2019 (ARI)")
from sklearn.metrics import adjusted_rand_score
C19 = R19.corr(); D19 = 1-C19.values; np.fill_diagonal(D19,0)
Z19 = linkage(squareform(D19, checks=False), method="average")
for k in range(2, 9):
    lab = fcluster(Z, k, "maxclust")
    sil = silhouette_score(D, lab, metric="precomputed")
    within = np.mean([dist_xy[np.ix_(lab==c, lab==c)][np.triu_indices((lab==c).sum(),1)].mean()
                      for c in set(lab) if (lab==c).sum() > 1] or [np.nan])
    ari = adjusted_rand_score(lab, fcluster(Z19, k, "maxclust"))
    print(f" {k} | {sil:6.3f} | {sorted(np.bincount(lab)[1:].tolist(), reverse=True)} | {within/all_mean:.2f} | {ari:.2f}")

print("\nmean correlation of each sensor with all others (lowest 6):")
mc = ((C.sum()-1)/(len(C)-1)).sort_values().head(6).round(3); print(mc.to_dict())
for k in (4, 5, 6):
    lab = pd.Series(fcluster(Z, k, "maxclust"), index=sens)
    print(f"\nk={k} members:")
    for c in sorted(lab.unique(), key=lambda c: -(lab==c).sum()):
        m = lab[lab==c].index.tolist(); cx, cy = xy.loc[m].mean()
        print(f"  zone{c} (n={len(m)}, centroid=({cx:.0f},{cy:.0f})): {m}")

print("\n=== excluding n215 (unreliable sensor) ===")
keep = [s for s in sens if s != "n215"]
C2 = R18[keep].corr(); D2 = 1-C2.values; np.fill_diagonal(D2,0)
Z2 = linkage(squareform(D2, checks=False), method="average")
C2b = R19[keep].corr(); D2b = 1-C2b.values; np.fill_diagonal(D2b,0)
Z2b = linkage(squareform(D2b, checks=False), method="average")
xy2 = xy.loc[keep]; dxy = np.sqrt(((xy2.values[:,None,:]-xy2.values[None,:,:])**2).sum(-1)); allm = dxy[np.triu_indices(len(keep),1)].mean()
for k in range(3, 8):
    lab = fcluster(Z2, k, "maxclust")
    sil = silhouette_score(D2, lab, metric="precomputed")
    within = np.mean([dxy[np.ix_(lab==c, lab==c)][np.triu_indices((lab==c).sum(),1)].mean() for c in set(lab) if (lab==c).sum()>1])
    ari = adjusted_rand_score(lab, fcluster(Z2b, k, "maxclust"))
    print(f" k={k} sil={sil:.3f} sizes={sorted(np.bincount(lab)[1:].tolist(), reverse=True)} within-dist ratio={within/allm:.2f} ARI2019={ari:.2f}")
for k in (5,):
    lab = pd.Series(fcluster(Z2, k, "maxclust"), index=keep)
    for c in sorted(lab.unique(), key=lambda c: -(lab==c).sum()):
        m = lab[lab==c].index.tolist(); cx, cy = xy.loc[m].mean(); print(f"  k=5 zone{c} n={len(m)} centroid=({cx:.0f},{cy:.0f}): {m}")
    near = {}
    for s in ["n215"]:
        d = {c: np.sqrt(((xy.loc[lab[lab==c].index].values - xy.loc[s].values)**2).sum(1)).min() for c in lab.unique()}
        print("  n215 nearest zone by distance:", min(d, key=d.get), {k2: round(v) for k2, v in d.items()})
