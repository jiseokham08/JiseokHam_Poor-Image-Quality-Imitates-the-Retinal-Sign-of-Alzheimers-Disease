import os

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

import blur_score as bs
import validate_mbrset as V

PRIV = V.PRIV
SCORES = os.path.join(PRIV, "blur_scores_mbrset.csv")
GATE = 2.6
THRESHOLDS = [2.4, 2.6, 2.8, 3.0, 3.5, 4.0]
FD = "Fractal_dimension"
AD_FD = 1.13
MIN_CELL = V.MIN_CELL
N_BOOT = V.N_BOOT
SEED = 11


try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass


def _cell(n):
    return "<3" if 0 < n < MIN_CELL else str(int(n))


def _rate(k, n):
    ok = n >= MIN_CELL and not (0 < k < MIN_CELL) and not (0 < n - k < MIN_CELL)
    return round(100 * k / n, 1) if ok else np.nan


def _boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    if len(x) < MIN_CELL:
        return np.nan, np.nan
    bs_ = [rng.choice(x, len(x)).mean() for _ in range(N_BOOT)]
    lo, hi = np.percentile(bs_, [2.5, 97.5])
    return round(lo, 2), round(hi, 2)


def _auc(pos, neg):
    if len(pos) < MIN_CELL or len(neg) < MIN_CELL:
        return np.nan
    return mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg))


def _bool(s):
    return s.astype(str).str.lower().map({"true": True, "false": False})


def score(resume=True):
    man = pd.read_csv(os.path.join(PRIV, "manifest.csv"), dtype={"stem": str})
    rows = []
    if resume and os.path.exists(SCORES):
        rows = pd.read_csv(SCORES, dtype={"stem": str}).to_dict("records")
    have = {r["stem"] for r in rows}
    not_found = 0
    for stem, path in zip(man["stem"].astype(str), man["path"]):
        if stem in have:
            continue
        img = cv2.imread(path, cv2.IMREAD_COLOR) if (isinstance(path, str) and os.path.isfile(path)) else None
        if img is None:
            not_found += 1
            continue
        try:
            sc, d, n = bs.blur_score(img)
        except Exception:
            sc, d, n = np.nan, np.nan, 0
        rows.append(dict(stem=stem, blur_score=sc, fundus_diam=d, n_edges=n))
        if len(rows) % 100 == 0:
            pd.DataFrame(rows).to_csv(SCORES, index=False)
            print(f"  scored {len(rows)} of {len(man)} ...", flush=True)
    out = pd.DataFrame(rows, columns=["stem", "blur_score", "fundus_diam", "n_edges"])
    out.to_csv(SCORES, index=False)
    print(f"Photos in manifest: {len(man)} | with a blur score: {int(out['blur_score'].notna().sum())} | "
          f"score could not be measured: {_cell(int(out['blur_score'].isna().sum()))} | "
          f"image file not found: {_cell(not_found)}")
    if not_found:
        print("Some image files were not found. Run  _ = V.prepare()  first (it unzips mBRSET), then  _ = G.score()  again.")
    d = out["fundus_diam"].dropna()
    if len(d) >= MIN_CELL:
        print(f"Fundus diameter in the files: median {d.median():.0f} px "
              f"(middle half {d.quantile(.25):.0f} to {d.quantile(.75):.0f})")
    return None


def _load():
    long = pd.read_csv(os.path.join(PRIV, "step7_long.csv"), dtype={"stem": str})
    sc = pd.read_csv(SCORES, dtype={"stem": str})
    df = long.merge(sc[["stem", "blur_score"]].drop_duplicates("stem"), on="stem", how="left")
    df[FD] = pd.to_numeric(df[FD], errors="coerce")
    df["good"] = _bool(df["good"]).fillna(False).astype(bool)
    df["am_ok"] = _bool(df["am_accepted"]) if "am_accepted" in df else np.nan
    return df


def _pairs(df):
    rows = []
    for _, g in df[df["view"].notna()].groupby("eye"):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a["view"] != b["view"]:
            continue
        if pd.isna(a[FD]) or pd.isna(b[FD]) or pd.isna(a["blur_score"]) or pd.isna(b["blur_score"]):
            continue
        mean = (a[FD] + b[FD]) / 2
        hi, lo = (a, b) if a["blur_score"] >= b["blur_score"] else (b, a)
        row = dict(pair=a["pair"], d_fd=100 * (hi[FD] - lo[FD]) / mean,
                   d_score=hi["blur_score"] - lo["blur_score"],
                   s_max=hi["blur_score"], q_eff=np.nan, s_bad=np.nan)
        if a["pair"] == "GB":
            bad, good = (a, b) if not a["good"] else (b, a)
            row["q_eff"] = 100 * (bad[FD] - good[FD]) / mean
            row["s_bad"] = bad["blur_score"]
        rows.append(row)
    return pd.DataFrame(rows, columns=["pair", "d_fd", "d_score", "s_max", "q_eff", "s_bad"])


def table_scores(df):
    groups = [("all photos", df), ("expert good", df[df["good"]]), ("expert bad", df[~df["good"]]),
              ("AutoMorph accepted", df[df["am_ok"] == True]), ("AutoMorph rejected", df[df["am_ok"] == False])]
    rows = []
    for name, g in groups:
        s = g["blur_score"].dropna()
        show = len(s) >= MIN_CELL
        rows.append(dict(group=name, n=_cell(len(s)),
                         median=round(s.median(), 2) if show else np.nan,
                         q1=round(s.quantile(.25), 2) if show else np.nan,
                         q3=round(s.quantile(.75), 2) if show else np.nan))
    return pd.DataFrame(rows)


def table_pass(df, thresholds=THRESHOLDS):
    v = df.dropna(subset=["blur_score"])
    rows = []
    for T in thresholds:
        r = dict(threshold=T)
        for name, g in [("all", v), ("expert_good", v[v["good"]]), ("expert_bad", v[~v["good"]])]:
            r[f"pass_pct_{name}"] = _rate(int((g["blur_score"] <= T).sum()), len(g))
        rows.append(r)
    return pd.DataFrame(rows)


def table_gate_vs_automorph(df, gate=GATE):
    v = df.dropna(subset=["blur_score"])
    v = v[v["good"] & v["am_ok"].notna()]
    t = pd.crosstab(np.where(v["blur_score"] <= gate, f"score <= {gate}", f"score > {gate}"),
                    np.where(v["am_ok"] == True, "AutoMorph accepted", "AutoMorph rejected"))
    t.index.name = None
    t.columns.name = None
    return t.apply(lambda col: col.map(_cell))


def table_within_eye(p, rng):
    rows = []
    for name, g in [("all pairs", p), ("good + good", p[p["pair"] == "GG"]),
                    ("good + bad", p[p["pair"] == "GB"]), ("bad + bad", p[p["pair"] == "BB"])]:
        n = len(g)
        if n < MIN_CELL:
            rows.append(dict(pairs=name, n=_cell(n)))
            continue
        lo, hi = _boot_ci(g["d_fd"], rng)
        rho, pval = spearmanr(g["d_score"], g["d_fd"]) if n >= 5 else (np.nan, np.nan)
        den = float((g["d_score"] ** 2).sum())
        rows.append(dict(pairs=name, n=_cell(n),
                         median_score_gap=round(g["d_score"].median(), 2),
                         fd_blurrier_minus_sharper_pct=round(g["d_fd"].mean(), 2), ci_low=lo, ci_high=hi,
                         pct_pairs_blurrier_has_lower_fd=_rate(int((g["d_fd"] < 0).sum()), n),
                         spearman_rho=round(rho, 2), p_value=(f"{pval:.1g}" if np.isfinite(pval) else ""),
                         fd_pct_per_score_unit=round(float((g["d_score"] * g["d_fd"]).sum()) / den, 2) if den > 0 else np.nan))
    return pd.DataFrame(rows)


def table_quality_vs_gate(p, rng, gate=GATE):
    g = p[p["pair"] == "GB"]
    rows = []
    for name, s in [("all good + bad pairs", g),
                    (f"bad photo passes the gate (score <= {gate})", g[g["s_bad"] <= gate]),
                    (f"bad photo fails the gate (score > {gate})", g[g["s_bad"] > gate]),
                    ("both photos pass the gate", g[g["s_max"] <= gate])]:
        n = len(s)
        lo, hi = _boot_ci(s["q_eff"], rng)
        rows.append(dict(group=name, n=_cell(n),
                         fd_bad_minus_good_pct=round(s["q_eff"].mean(), 2) if n >= MIN_CELL else np.nan,
                         ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


def table_repeat_vs_gate(p, thresholds=THRESHOLDS):
    rows = []
    for name, g in [("all pairs", p), ("good + good pairs", p[p["pair"] == "GG"])]:
        for T in list(thresholds) + [np.inf]:
            s = g[g["s_max"] <= T]
            n = len(s)
            rng_ = 1.96 * np.sqrt(np.mean(s["d_fd"] ** 2) / 2) if n >= MIN_CELL else np.nan
            rows.append(dict(pairs=name, both_photos_score_at_most=("no gate" if np.isinf(T) else T), n=_cell(n),
                             single_photo_95_range_pct=round(rng_, 2) if n >= MIN_CELL else np.nan,
                             mean_abs_fd_gap_pct=round(s["d_fd"].abs().mean(), 2) if n >= MIN_CELL else np.nan,
                             within_benchmark=(bool(rng_ < AD_FD) if n >= MIN_CELL else None)))
    return pd.DataFrame(rows)


def analyze(gate=GATE):
    pd.set_option("display.width", 220)
    rng = np.random.default_rng(SEED)
    df = _load()
    print(f"Photos: {len(df)} | with a blur score: {int(df['blur_score'].notna().sum())} | "
          f"with a valid FD: {int(df[FD].notna().sum())}")

    t1 = table_scores(df)
    v = df.dropna(subset=["blur_score"])
    auc_bad = _auc(v.loc[~v["good"], "blur_score"], v.loc[v["good"], "blur_score"])
    auc_rej = _auc(v.loc[v["am_ok"] == False, "blur_score"], v.loc[v["am_ok"] == True, "blur_score"])
    print("\n1. Blur score by label (higher = blurrier)\n", t1.to_string(index=False))
    print(f"   AUC, score separates expert-bad from expert-good photos: {auc_bad:.3f}")
    print(f"   AUC, score separates AutoMorph-rejected from accepted photos: {auc_rej:.3f}")

    t2 = table_pass(df)
    print("\n2. Photos that pass a gate 'score <= threshold' (%)\n", t2.to_string(index=False))
    print(f"\n   Expert-good photos: gate {gate} against AutoMorph's own quality check (counts)\n",
          table_gate_vs_automorph(df, gate).to_string())

    p = _pairs(df)
    print(f"\nEyes with two photos of the same view, valid FD and a score in both: {_cell(len(p))}")
    t3 = table_within_eye(p, rng)
    print("\n3. Within one eye: FD of the blurrier photo minus FD of the sharper photo (%)\n", t3.to_string(index=False))
    t4 = table_quality_vs_gate(p, rng, gate)
    print("\n4. Drop in FD caused by the expert-bad photo of an eye, split by the gate (%)\n", t4.to_string(index=False))
    t5 = table_repeat_vs_gate(p)
    print("\n5. Agreement of two photos of one eye when both pass the gate "
          f"(single-photo 95% range, benchmark {AD_FD}%)\n", t5.to_string(index=False))

    for name, t in [("scores", t1), ("pass", t2), ("within_eye", t3), ("quality", t4), ("repeat", t5)]:
        t.to_csv(os.path.join(PRIV, f"agg_gate_{name}.csv"), index=False)
    print("\nSaved: agg_gate_scores.csv, agg_gate_pass.csv, agg_gate_within_eye.csv, agg_gate_quality.csv, "
          "agg_gate_repeat.csv (aggregate tables, private folder)")
    return None
