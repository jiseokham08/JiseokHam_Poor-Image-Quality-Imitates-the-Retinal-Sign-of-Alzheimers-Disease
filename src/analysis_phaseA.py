import os

import numpy as np
import pandas as pd

import sweep

RESULTS = os.path.join(sweep.DRIVE_ROOT, "results")
AD_TABLE = os.path.join(sweep.DRIVE_ROOT, "ad_effect_sizes.csv")
METRICS = list(sweep.METRICS)
BASELINE_QA_FAIL = 21 / 80
RNG = np.random.default_rng(20260926)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (c - h, c + h)


def icc_2_1(x, y):
    data = np.column_stack([x, y]).astype(float)
    n, k = data.shape
    if n < 3:
        return np.nan
    grand = data.mean()
    ss_rows = k * ((data.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((data.mean(axis=0) - grand) ** 2).sum()
    ss_tot = ((data - grand) ** 2).sum()
    ss_err = ss_tot - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return (msr - mse) / denom if denom > 0 else np.nan


def icc_boot_ci(x, y, reps=2000):
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 5:
        return (np.nan, np.nan)
    vals = []
    for _ in range(reps):
        i = RNG.integers(0, n, n)
        v = icc_2_1(x[i], y[i])
        if np.isfinite(v):
            vals.append(v)
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


def icc_label(v):
    if not np.isfinite(v):
        return "n/a"
    return "poor" if v < 0.5 else "moderate" if v < 0.75 else "good" if v < 0.9 else "excellent"


def load():
    long = pd.read_csv(os.path.join(sweep.DRIVE_ROOT, "phaseA_long.csv"))
    base = sweep.load_features(os.path.join(sweep.DRIVE_ROOT, "baseline"))
    base["stem"] = base["Name"].map(lambda s: sweep.decode_name(s)[0])
    base = base.set_index("stem")
    return long, base


def failure_table(long):
    rows = []
    for (t, L), g in long.groupby(["type", "level"]):
        n = len(g)
        for what in ["measured", "valid"]:
            k = int((~g[what].astype(bool)).sum())
            lo, hi = wilson_ci(k, n)
            rows.append(dict(type=t, level=L, outcome=f"not_{what}", n=n,
                             failures=k, rate=k / n, ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)


AD_LITERATURE = {
    "Fractal_dimension": dict(
        pct=-1.13, source="williams2015ad",
        note="Total FD. Williams -1.13% (d=-0.30, n=213/294); Cheung -1.73% (d=-0.41). "
             "Consistent direction in all cohorts."),
    "CRVE_Knudtson_zone_b": dict(
        pct=-7.12, source="frost2013ad",
        note="Frost -7.12% (d=-0.83); Cheung -9.91% (d=-0.71); Williams +0.06% (n.s.). "
             "INCONSISTENT across cohorts."),
    "CRAE_Knudtson_zone_b": dict(
        pct=-4.80, source="frost2013ad",
        note="Frost -4.80% (d=-0.58); Cheung -8.96% (d=-0.63); Williams +1.81% (p=.029, "
             "opposite direction). INCONSISTENT across cohorts."),
    "AVR_Knudtson_zone_b": dict(
        pct=np.nan, source="",
        note="Not tested in the three papers (only derivable from group means)."),
    "Tortuosity_density": dict(
        pct=np.nan, source="",
        note="SIVA curvature tortuosity differs in definition from AutoMorph tortuosity "
             "density, and direction conflicts (Cheung +18%, Williams -4.9%, Frost -9.2%)."),
    "Vessel_density": dict(
        pct=np.nan, source="",
        note="Not reported in these papers; Kwapong 2025 reports lower density in AD "
             "(numbers not yet extracted)."),
}


def load_ad_effects():
    used = {m: AD_LITERATURE[m]["pct"] for m in METRICS}
    if os.path.exists(AD_TABLE):
        t = pd.read_csv(AD_TABLE)
        used.update(dict(zip(t["metric"], t["ad_vs_control_pct"])))
    os.makedirs(RESULTS, exist_ok=True)
    pd.DataFrame([dict(metric=m, ad_vs_control_pct=used[m],
                       source_key=AD_LITERATURE[m]["source"], note=AD_LITERATURE[m]["note"])
                  for m in METRICS]).to_csv(os.path.join(RESULTS, "ad_thresholds_used.csv"), index=False)
    return used


def metric_table(long, base):
    ad = load_ad_effects()
    rows = []
    for (t, L), g in long.groupby(["type", "level"]):
        for m in METRICS:
            v = g[g["valid"].astype(bool)]
            deg = pd.to_numeric(v[m], errors="coerce")
            clean = pd.to_numeric(v["stem"].map(base[m]), errors="coerce")
            ok = deg.notna() & clean.notna()
            deg, clean = deg[ok].values, clean[ok].values
            pct = 100 * (deg - clean) / clean
            n = len(pct)
            icc = icc_2_1(clean, deg) if n >= 3 else np.nan
            icc_lo, icc_hi = icc_boot_ci(clean, deg) if n >= 5 else (np.nan, np.nan)
            bias = pct.mean() if n else np.nan
            sd = pct.std(ddof=1) if n > 1 else np.nan
            loa_half = 1.96 * sd if n > 1 else np.nan
            ad_pct = ad.get(m, np.nan)
            exceeds = (np.isfinite(ad_pct) and np.isfinite(loa_half)
                       and loa_half >= abs(ad_pct))
            worst = (max(abs(bias - loa_half), abs(bias + loa_half))
                     if n > 1 else np.nan)
            exceeds_any = (np.isfinite(ad_pct) and np.isfinite(worst)
                           and worst >= abs(ad_pct))
            mimics = (np.isfinite(ad_pct) and np.isfinite(bias)
                      and np.sign(bias) == np.sign(ad_pct)
                      and abs(bias) >= 0.5 * abs(ad_pct))
            rows.append(dict(
                type=t, level=L, metric=m, n_valid=n,
                median_pct=np.median(pct) if n else np.nan,
                median_abs_pct=np.median(np.abs(pct)) if n else np.nan,
                iqr_pct=(np.percentile(pct, 75) - np.percentile(pct, 25)) if n else np.nan,
                icc=icc, icc_ci_low=icc_lo, icc_ci_high=icc_hi, icc_label=icc_label(icc),
                ba_bias_pct=bias, ba_loa_low=bias - loa_half if n > 1 else np.nan,
                ba_loa_high=bias + loa_half if n > 1 else np.nan,
                ad_vs_control_pct=ad_pct,
                error_exceeds_ad_effect=exceeds if np.isfinite(ad_pct) else None,
                worst_loa_abs_pct=worst,
                loa_reaches_ad_effect=exceeds_any if np.isfinite(ad_pct) else None,
                bias_mimics_ad=mimics if np.isfinite(ad_pct) else None))
    return pd.DataFrame(rows)


INK = "#1a1a19"
MUTED = "#6b6a63"
GRID = "#e6e5de"
LEVEL_COLORS = {2: "#2a78d6", 4: "#eb6834"}
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def fig_failure(fail, path):
    import matplotlib.pyplot as plt
    d = fail[fail["outcome"] == "not_valid"].pivot(index="type", columns="level", values="rate")
    lo = fail[fail["outcome"] == "not_valid"].pivot(index="type", columns="level", values="ci_low")
    hi = fail[fail["outcome"] == "not_valid"].pivot(index="type", columns="level", values="ci_high")
    order = d.max(axis=1).sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(order) + 1.2), dpi=200)
    for j, L in enumerate(sorted(d.columns)):
        yy = y + (j - 0.5) * 0.36
        v = 100 * d.loc[order, L]
        err = [100 * (d.loc[order, L] - lo.loc[order, L]), 100 * (hi.loc[order, L] - d.loc[order, L])]
        ax.barh(yy, v, height=0.32, color=LEVEL_COLORS.get(L, SEQ[4]),
                label=f"Level {L}", edgecolor="white", linewidth=1)
        ax.errorbar(v, yy, xerr=err, fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=2)
    ax.set_yticks(y, [t.replace("_", " ") for t in order], color=INK, fontsize=8)
    ax.set_xlabel("Images with at least one main metric missing or invalid (%)", color=INK, fontsize=8)
    ax.set_xlim(0, 100)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("Measurement failure by degradation type (95% Wilson CI)", color=INK, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_heatmap(tab, path, level=4):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    d = tab[tab["level"] == level].pivot(index="type", columns="metric", values="median_abs_pct")[METRICS]
    d = d.loc[d.mean(axis=1).sort_values().index]
    bounds = [0, 1, 2.5, 5, 10, 20, 40, 1e9]
    cmap, norm = ListedColormap(SEQ), BoundaryNorm(bounds, len(SEQ))
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(d) + 1.6), dpi=200)
    ax.imshow(np.ma.masked_invalid(d.values), cmap=cmap, norm=norm, aspect="auto")
    for i, j in zip(*np.where(~np.isfinite(d.values))):
        ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor="#e1e0d9",
                                   hatch="///", edgecolor="#b5b4ad", lw=0))
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.values[i, j]
            txt = "all failed" if not np.isfinite(v) else f"{v:.1f}"
            dark = np.isfinite(v) and v >= 10
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if dark else INK)
    short = {"Fractal_dimension": "FD", "Vessel_density": "Vessel\ndensity",
             "Tortuosity_density": "Tortuosity\ndensity", "CRAE_Knudtson_zone_b": "CRAE",
             "CRVE_Knudtson_zone_b": "CRVE", "AVR_Knudtson_zone_b": "AVR"}
    ax.set_xticks(range(len(METRICS)), [short[m] for m in METRICS], fontsize=8, color=INK)
    ax.set_yticks(range(len(d)), [t.replace("_", " ") for t in d.index], fontsize=8, color=INK)
    ax.set_xticks(np.arange(-.5, len(METRICS)), minor=True)
    ax.set_yticks(np.arange(-.5, len(d)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Median |% error| vs the same image's clean value (level {level}; "
                 "measurable images only)",
                 color=INK, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run():
    os.makedirs(RESULTS, exist_ok=True)
    long, base = load()
    fail = failure_table(long)
    tab = metric_table(long, base)
    fail.to_csv(os.path.join(RESULTS, "failure_rates.csv"), index=False)
    tab.to_csv(os.path.join(RESULTS, "metric_summary.csv"), index=False)
    fig_failure(fail, os.path.join(RESULTS, "fig_failure.png"))
    fig_heatmap(tab, os.path.join(RESULTS, "fig_error_heatmap.png"), level=4)
    print(f"Saved to {RESULTS}")
    return fail, tab


if __name__ == "__main__":
    run()
