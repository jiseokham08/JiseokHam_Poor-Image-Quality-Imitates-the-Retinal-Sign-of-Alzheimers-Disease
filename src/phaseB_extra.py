import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

LONG = "/content/drive/MyDrive/NeuroLens/sweep_phaseA/phaseB_long.csv"
AD_FD = 1.13
THRESHOLDS = [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.8, 3.0]


def _load(path=LONG):
    d = pd.read_csv(path, dtype={"stem": str})
    d["beyond"] = d.pct_FD <= -AD_FD
    d["unsafe"] = (~d.fd_valid) | (d.pct_FD <= -AD_FD)
    d["dscore"] = d.blur_score - d.clean_blur_score
    return d


def per_setting(d):
    rows = []
    for (t, L), g in d.groupby(["type", "level"]):
        x = g.pct_FD.dropna(); n = len(x)
        m, s = x.mean(), x.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append(dict(type=t, level=L, n=n, mean=m, ci_lo=m - h, ci_hi=m + h, sd=s,
                         n_beyond=int((x <= -AD_FD).sum()), n_all6=int(g.valid_all6.sum()),
                         n_fd_invalid=int((~g.fd_valid).sum())))
    return pd.DataFrame(rows)


def gate_ability(d):
    rows = []
    for name, sub in [("all", d), ("defocus", d[d.type == "defocusB"]), ("motion", d[d.type == "motionB"])]:
        v = sub.dropna(subset=["blur_score"]); w = v.dropna(subset=["pct_FD"])
        r = spearmanr(w.blur_score, w.pct_FD); r2 = spearmanr(w.dscore, w.pct_FD)
        rows.append(dict(set=name, n=len(v), n_unsafe=int(v.unsafe.sum()),
                         auc_score=roc_auc_score(v.unsafe, v.blur_score),
                         auc_increase_over_clean=roc_auc_score(v.unsafe, v.dscore),
                         rho_score_vs_fd=r[0], rho_increase_vs_fd=r2[0], n_rho=len(w)))
    return pd.DataFrame(rows)


def gate_thresholds(d, thresholds=THRESHOLDS):
    rows = []
    for name, sub in [("all", d), ("defocus", d[d.type == "defocusB"])]:
        v = sub.dropna(subset=["blur_score"])
        for T in thresholds:
            k = v[v.blur_score <= T]; x = k.pct_FD.dropna()
            if len(x) < 5:
                rows.append(dict(set=name, T=T, n_kept=len(k))); continue
            b, s = x.mean(), x.std(ddof=1)
            rows.append(dict(set=name, T=T, n_kept=len(k), n_unsafe_in_kept=int(k.unsafe.sum()),
                             bias=b, loa_lo=b - 1.96 * s, loa_hi=b + 1.96 * s,
                             n_unsafe_rejected=int((v[v.unsafe].blur_score > T).sum()), n_unsafe_total=int(v.unsafe.sum())))
    return pd.DataFrame(rows)


def report(path=LONG):
    pd.set_option("display.width", 220)
    d = _load(path)
    print("rows", len(d), "| source images", d.stem.nunique(), "| FD valid", int(d.fd_valid.sum()))
    print("\n--- 1. FD change per setting (%), t-based 95% CI"); print(per_setting(d).round(3).to_string(index=False))
    print("\n--- 2. vessel density change per setting (%)")
    print(d.groupby(["type", "level"]).pct_VD.agg(["count", "mean", "std"]).round(2).to_string())
    c = d.drop_duplicates("stem").clean_blur_score
    print("\n--- 3. blur score | clean images: n %d, min %.2f, q1 %.2f, median %.2f, q3 %.2f, max %.2f" %
          (c.notna().sum(), c.min(), c.quantile(.25), c.median(), c.quantile(.75), c.max()))
    print(d.groupby(["type", "level"]).blur_score.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("\n--- 4. does the blur score separate unsafe from safe images?"); print(gate_ability(d).round(3).to_string(index=False))
    print("\n--- 5. gate thresholds (images with score <= T pass)"); print(gate_thresholds(d).round(2).to_string(index=False))
