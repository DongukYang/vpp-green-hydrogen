"""
s5_siting_weights.py — weights of the siting index derived from the data (Sections 2.4 and 3.4 (iv))
=====================================================================================================
Eq. (9) is a weighted sum whose weights (0.4, 0.4, -0.2) express a planning preference. Besides the eight
weight sets chosen by judgment, the weights are here derived from the decision matrix itself, with no
analyst input, to see whether the selected bus changes.

  Shannon entropy   w_j proportional to (1 - e_j),  e_j = -k sum_i p_ij ln p_ij
                    criteria whose values are more dispersed across the candidates carry more weight
  CRITIC            w_j proportional to sigma_j sum_k (1 - r_jk)       (Diakoulaki et al., 1995)
                    contrast of a criterion (standard deviation) times its independence of the others

V_min and lambda are benefit criteria, losses a cost criterion. All three are min-max normalized and the
loss column is inverted to (1 - loss), so that every criterion is "higher is better" before weighting.

Input : siting_results.csv (05_siting.py)
Output: objective_weights.csv
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vppgh.paths import OUT  # noqa: E402

df = pd.read_csv(os.path.join(OUT, "siting_results.csv"))
crit = ["vmin", "lam", "loss"]
benefit = {"vmin": True, "lam": True, "loss": False}

# min-max normalization, all criteria oriented "higher is better"
X = pd.DataFrame(index=df.index)
for c in crit:
    v = df[c].astype(float)
    n = (v - v.min()) / (v.max() - v.min())
    X[c] = n if benefit[c] else 1.0 - n

# Shannon entropy weights
P = X + 1e-12
P = P / P.sum(axis=0)
k = 1.0 / np.log(len(X))
e = -k * (P * np.log(P)).sum(axis=0)
d = 1.0 - e
w_ent = d / d.sum()

# CRITIC weights
sigma = X.std(ddof=1)
R = X.corr()
C = sigma * (1.0 - R).sum(axis=0)
w_cri = C / C.sum()

# weights of Eq. (9) on the same "higher is better" basis:
#   0.4 V + 0.4 lambda - 0.2 loss = 0.4 V + 0.4 lambda + 0.2 (1 - loss) - 0.2,
# and the constant -0.2 shifts every candidate equally, so the ranking is that of (0.4, 0.4, 0.2).
w_man = pd.Series({"vmin": 0.4, "lam": 0.4, "loss": 0.2})

# (1) the eight weight sets of Section 2.4
SWEEP = [
    (0.6, 0.2, 0.2),
    (0.5, 0.3, 0.2),
    (0.4, 0.4, 0.2),
    (0.3, 0.5, 0.2),
    (0.2, 0.6, 0.2),
    (0.35, 0.35, 0.3),
    (0.3, 0.3, 0.4),
    (0.25, 0.25, 0.5),
]
print("weights (V_min, lambda, loss) -> five leading buses:")
first = []
for w in SWEEP:
    s_ = w[0] * X["vmin"] + w[1] * X["lam"] + w[2] * X["loss"]
    top = df.bus[s_.sort_values(ascending=False).index].tolist()
    first.append(top[0])
    print(f"  {w} -> {top[:5]}")
print(f"  first-ranked bus the same for all {len(SWEEP)} sets: " f"{len(set(first)) == 1}  (bus {first[0]})")

print("\nstanding of the selected bus on each criterion:")
w_bus = first[0]
for c in crit:
    rk = X[c].rank(ascending=False, method="min")
    pos = int(rk[df.bus == w_bus].iloc[0])
    raw = df[c]
    print(f"  {c:5s}: rank {pos}/{len(df)} | range across the candidates " f"{raw.min():.4g} to {raw.max():.4g}")

# (2) weights derived from the decision matrix
print("\nweights derived from the decision matrix:")
tab = pd.DataFrame({"Eq. (9)": w_man, "entropy": w_ent, "CRITIC": w_cri})
print(tab.round(3).to_string())

print("\nfive leading buses under each weighting:")
res = {}
for name, w in [("Eq. (9)", w_man), ("entropy", w_ent), ("CRITIC", w_cri)]:
    s = (X * w).sum(axis=1)
    order = df.bus[s.sort_values(ascending=False).index].tolist()
    res[name] = order
    print(f"  {name:8s}: {order[:5]}")

same = all(r[0] == res["Eq. (9)"][0] for r in res.values())
print(f"\nfirst-ranked bus the same under all three weightings: {same}" f"  (bus {res['Eq. (9)'][0]})")

pd.DataFrame(
    {
        "criterion": crit,
        "w_manuscript": [w_man[c] for c in crit],
        "w_entropy": [w_ent[c] for c in crit],
        "w_critic": [w_cri[c] for c in crit],
        "first_bus_judgment_sets": first[0] if len(set(first)) == 1 else -1,
        "top5_entropy": " ".join(str(int(b)) for b in res["entropy"][:5]),
        "top5_critic": " ".join(str(int(b)) for b in res["CRITIC"][:5]),
    }
).to_csv(os.path.join(OUT, "objective_weights.csv"), index=False)
