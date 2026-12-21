import os
import glob
import zipfile

import numpy as np
import pandas as pd

import sweep
from analysis_phaseA import wilson_ci, AD_LITERATURE

MB_ZIP = "/content/drive/MyDrive/NeuroLens_private/mbrset-1.0.zip"
MB_ROOT = "/content/mbrset"
PRIV = "/content/drive/MyDrive/NeuroLens_private/step7"
WORK = "/content/mb_work"
N_GOOD_PAIRS = 100
BATCH = 80
SEED = 7
MIN_CELL = 3
N_BOOT = 2000
FORCE_ALL = True
PREFIX = "mbs" if FORCE_ALL else "mb"

METRICS = list(sweep.METRICS)
SHORT = {"Fractal_dimension": "FD", "Vessel_density": "VD",
         "Tortuosity_density": "TortD", "CRAE_Knudtson_zone_b": "CRAE",
         "CRVE_Knudtson_zone_b": "CRVE", "AVR_Knudtson_zone_b": "AVR"}


IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _safe(stem):
    return str(stem).replace(".", "_")


def _stem(x):
    b = os.path.basename(str(x))
    root, ext = os.path.splitext(b)
    return root if ext.lower() in IMG_EXT else b


def _cell(n):
    return "<3" if 0 < n < MIN_CELL else str(int(n))


def prepare():
    if not glob.glob(f"{MB_ROOT}/**/labels_mbrset.csv", recursive=True):
        print("Unzipping mBRSET to local disk (~2-4 min) ...", flush=True)
        with zipfile.ZipFile(MB_ZIP) as z:
            z.extractall(MB_ROOT)
    lab_path = glob.glob(f"{MB_ROOT}/**/labels_mbrset.csv", recursive=True)[0]
    lab = pd.read_csv(lab_path)
    imgs = {}
    for ext in ("jpg", "jpeg", "png", "JPG", "PNG"):
        for p in glob.glob(f"{MB_ROOT}/**/*.{ext}", recursive=True):
            imgs[_stem(p)] = p
    lab["stem"] = lab["file"].map(_stem)
    lab["path"] = lab["stem"].map(imgs)
    print(f"Labels: {len(lab)} rows | images found: {lab['path'].notna().sum()}")
    return lab


def select(lab):
    lab = lab[lab["path"].notna()].copy()
    good_label = lab["final_quality"].value_counts().idxmax()
    lab["good"] = lab["final_quality"] == good_label
    print(f"'good' quality label inferred as the majority value "
          f"(n={int(lab['good'].sum())}); 'bad' n={int((~lab['good']).sum())}")
    lab["eye"] = lab.groupby(["patient", "laterality"]).ngroup()
    size = lab.groupby("eye")["stem"].transform("size")
    lab = lab[size == 2].copy()
    ng = lab.groupby("eye")["good"].transform("sum")
    lab["pair"] = ng.map({2: "GG", 1: "GB", 0: "BB"})

    rng = np.random.default_rng(SEED)
    gg_eyes = lab.loc[lab["pair"] == "GG", "eye"].unique()
    keep_gg = rng.choice(gg_eyes, size=min(N_GOOD_PAIRS, len(gg_eyes)), replace=False)
    sub = lab[(lab["pair"] != "GG") | lab["eye"].isin(keep_gg)].copy()

    os.makedirs(PRIV, exist_ok=True)
    cols = ["stem", "path", "eye", "pair", "good", "final_artifacts"]
    sub[cols].to_csv(os.path.join(PRIV, "manifest.csv"), index=False)
    print("Selected eyes by pair type:",
          {k: _cell(v) for k, v in sub.groupby("pair")["eye"].nunique().items()})
    print(f"Selected images: {len(sub)} -> "
          f"{int(np.ceil(len(sub) / BATCH))} AutoMorph batches of <= {BATCH}")
    return sub


def run_automorph_forced(data_dir, log_path):
    import subprocess
    cmd = f"""
    eval "$(conda shell.bash hook)"
    source activate automorph
    unset PYTHONPATH
    export MPLBACKEND=Agg
    export AUTOMORPH_DATA="{data_dir}"
    cd "{sweep.AUTOMORPH_DIR}"
    python automorph_data.py
    python generate_resolution.py
    rm -rf "$AUTOMORPH_DATA/Results"/*
    (cd M0_Preprocess && python EyeQ_process_main.py)
    (cd M1_Retinal_Image_quality_EyePACS && sh test_outside.sh && python merge_quality_assessment.py)
    cp -n "$AUTOMORPH_DATA/Results/M1/Bad_quality/"* "$AUTOMORPH_DATA/Results/M1/Good_quality/" 2>/dev/null
    echo "forced: $(ls "$AUTOMORPH_DATA/Results/M1/Good_quality" | wc -l) images to M2"
    (cd M2_Vessel_seg && sh test_outside.sh)
    (cd M2_Artery_vein && sh test_outside.sh)
    (cd M2_lwnet_disc_cup && sh test_outside.sh)
    (cd M3_feature_zone/retipy && python create_datasets_disc_centred_B.py && python create_datasets_disc_centred_C.py && python create_datasets_macular_centred_B.py && python create_datasets_macular_centred_C.py)
    (cd M3_feature_whole_pic/retipy && python create_datasets_macular_centred.py && python create_datasets_disc_centred.py)
    python csv_merge.py
    """
    with open(log_path, "w") as log:
        return subprocess.run(["bash", "-c", cmd], stdout=log,
                              stderr=subprocess.STDOUT).returncode


def run(sub=None):
    import shutil
    if sub is None:
        sub = pd.read_csv(os.path.join(PRIV, "manifest.csv"), dtype={"stem": str})
    shuffled = sub.sample(frac=1, random_state=SEED)
    order = list(zip(shuffled["path"], shuffled["stem"].astype(str)))
    if len({_safe(st) for _, st in order}) != len(order):
        raise RuntimeError("safe-name collision in manifest - stop and report (no IDs)")
    chunks = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
    for b, paths in enumerate(chunks):
        name = f"{PREFIX}_{b:02d}"
        drive_dir = os.path.join(PRIV, name)
        if os.path.exists(os.path.join(drive_dir, "DONE")):
            print(f"[{name}] already done - skipped")
            continue
        if not os.path.exists(os.path.join(sweep.AUTOMORPH_DIR, "run.sh")):
            raise RuntimeError("AutoMorph not installed in this session - run the "
                               "install cells + fix cell first.")
        shutil.rmtree(drive_dir, ignore_errors=True)
        data_dir = os.path.join(WORK, name)
        shutil.rmtree(data_dir, ignore_errors=True)
        os.makedirs(os.path.join(data_dir, "images"))
        for i, (p, st) in enumerate(paths):
            try:
                ext = os.path.splitext(p)[1].lower() or ".jpg"
                shutil.copy(p, os.path.join(data_dir, "images", _safe(st) + ext))
            except Exception as e:
                raise RuntimeError(f"[{name}] could not copy image #{i} "
                                   f"({type(e).__name__}) - path withheld") from None
        print(f"[{name}] running AutoMorph on {len(paths)} images ...", flush=True)
        runner = run_automorph_forced if FORCE_ALL else sweep.run_automorph
        rc = runner(data_dir, os.path.join(data_dir, "automorph.log"))
        m3 = glob.glob(f"{data_dir}/Results/M3/*_Features.csv")
        lg = os.path.join(data_dir, "automorph.log")
        if os.path.exists(lg):
            keep = [l for l in open(lg, errors="ignore") if "Creating dataset with" not in l]
            open(lg, "w").writelines(keep)
        sweep.save_batch_results(data_dir, drive_dir)
        if rc == 0 and m3:
            open(os.path.join(drive_dir, "DONE"), "w").write(str(len(paths)))
            shutil.rmtree(data_dir, ignore_errors=True)
            print(f"[{name}] done")
        else:
            print(f"[{name}] FAILED (return code {rc}) - re-run to retry")
    print(f"Batches finished: "
          f"{len(glob.glob(os.path.join(PRIV, PREFIX + '_*', 'DONE')))}/{len(chunks)}")


def _m1_grades(folder):
    for f in glob.glob(os.path.join(folder, "M1_*.csv")):
        df = pd.read_csv(f)
        name_col = next((c for c in df.columns if c.lower() in ("name", "image")), None)
        pred_col = next((c for c in df.columns if "pred" in c.lower()), None)
        if name_col and pred_col:
            bad = df["softmax_bad"] if "softmax_bad" in df else 1.0
            acc = (df[pred_col] == 0) | ((df[pred_col] == 1) & (bad < 0.25))
            return pd.DataFrame({"stem": df[name_col].map(_stem),
                                 "am_grade": df[pred_col], "am_accepted": acc})
    return pd.DataFrame(columns=["stem", "am_grade", "am_accepted"])


def collect():
    man = pd.read_csv(os.path.join(PRIV, "manifest.csv"), dtype={"stem": str})
    feats, grades = [], []
    for folder in sorted(glob.glob(os.path.join(PRIV, PREFIX + "_*"))):
        f = sweep.load_features(folder)
        if len(f):
            feats.append(f)
        grades.append(_m1_grades(folder))
    f = pd.concat(feats, ignore_index=True) if feats else pd.DataFrame(columns=["Name", "view"])
    back = {_safe(st): st for st in man["stem"].astype(str)}
    f["stem"] = f["Name"].map(_stem).astype(str).map(back)
    f = f.dropna(subset=["stem"]).drop_duplicates("stem")
    g = pd.concat(grades) if grades else pd.DataFrame(columns=["stem"])
    g["stem"] = g["stem"].astype(str).map(back)
    g = g.dropna(subset=["stem"])
    out = man.merge(f[["stem", "view"] + [m for m in METRICS if m in f]], on="stem", how="left")
    out = out.merge(g.drop_duplicates("stem"), on="stem", how="left")
    out["measured"] = out["view"].notna()
    for m in METRICS:
        out[m] = pd.to_numeric(out.get(m), errors="coerce")
    for m in ("CRAE_Knudtson_zone_b", "CRVE_Knudtson_zone_b"):
        v = out[m][out[m] > 0]
        lo, hi = sweep.METRICS[m]
        if len(v) >= MIN_CELL:
            print(f"{SHORT[m]} raw: median {v.median():.0f}, "
                  f"{v.between(lo, hi).mean():.0%} inside validity window {lo}-{hi}")
    bad_cal = (out["CRAE_Knudtson_zone_b"] <= 0) | out["CRAE_Knudtson_zone_b"].isna() | \
              (out["CRVE_Knudtson_zone_b"] <= 0) | out["CRVE_Knudtson_zone_b"].isna()
    out.loc[bad_cal, "AVR_Knudtson_zone_b"] = np.nan
    for m, (lo, hi) in sweep.METRICS.items():
        out[m] = out[m].where(out[m].between(lo, hi))
    out["all_valid"] = out[METRICS].notna().all(axis=1)
    out.drop(columns=["path"]).to_csv(os.path.join(PRIV, "step7_long.csv"), index=False)
    print(f"Collected {len(out)} images | measured {out['measured'].mean():.1%} | "
          f"all 6 metrics valid {out['all_valid'].mean():.1%}")
    return out


def failure_by_label(out):
    rows = []
    for col, label in [("good", "expert quality"), ("final_artifacts", "expert artifacts")]:
        for val, g in out.groupby(col):
            n = len(g)
            acc = g["am_accepted"] if "am_accepted" in g else pd.Series(np.nan, index=g.index)
            for outcome, s in [("rejected by AutoMorph QC", acc.eq(False)),
                               ("no AutoMorph grade (lost in preprocessing)", acc.isna()),
                               ("not measured", ~g["measured"]),
                               ("not all-valid", ~g["all_valid"]),
                               ("FD invalid", g["Fractal_dimension"].isna())]:
                k = int(s.sum())
                lo, hi = wilson_ci(k, n)
                show = n >= MIN_CELL and not (0 < k < MIN_CELL) and not (0 < n - k < MIN_CELL)
                name = ({True: "good", False: "bad"}.get(bool(val)) if col == "good" else val)
                rows.append(dict(label=label, value=name, n=_cell(n), outcome=outcome,
                                 rate_pct=round(100 * k / n, 1) if show else np.nan,
                                 ci_low=round(100 * lo, 1) if show else np.nan,
                                 ci_high=round(100 * hi, 1) if show else np.nan))
    return pd.DataFrame(rows)


def _eye_table(out):
    rows = []
    for eye, g in out[out["measured"]].groupby("eye"):
        if len(g) != 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append(dict(eye=eye, pair=a["pair"], a=a, b=b,
                         views="+".join(sorted([a["view"], b["view"]]))))
    return rows


def _boot_mean_diff(x, y, rng):
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan
    bs = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(N_BOOT)]
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def pair_analysis(out):
    rng = np.random.default_rng(SEED)
    eyes = _eye_table(out)
    views = pd.Series([e["pair"] + " | " + e["views"] for e in eyes]).value_counts()
    rows = []
    for m in METRICS:
        ad = AD_LITERATURE[m]["pct"]
        d0, eff = [], []
        for e in eyes:
            if e["views"] != "disc+macula":
                continue
            disc, mac = (e["a"], e["b"]) if e["a"]["view"] == "disc" else (e["b"], e["a"])
            if pd.isna(disc[m]) or pd.isna(mac[m]):
                continue
            d = 100 * (disc[m] - mac[m]) / ((disc[m] + mac[m]) / 2)
            if e["pair"] == "GG":
                d0.append(d)
            elif e["pair"] == "GB":
                eff.append((d, "disc" if not disc["good"] else "macula"))
        d0 = np.array(d0)
        if len(d0) >= MIN_CELL:
            mu0 = d0.mean()
            rc = 1.96 * d0.std(ddof=1)
            single = rc / np.sqrt(2)
        else:
            mu0 = rc = single = np.nan
        signed = np.array([(d - mu0) if which == "disc" else -(d - mu0) for d, which in eff])
        if len(signed) >= MIN_CELL and len(d0) >= MIN_CELL:
            est = signed.mean()
            bs = []
            for _ in range(N_BOOT):
                m0 = rng.choice(d0, len(d0)).mean()
                idx = rng.integers(0, len(eff), len(eff))
                bs.append(np.mean([(eff[i][0] - m0) if eff[i][1] == "disc"
                                   else -(eff[i][0] - m0) for i in idx]))
            lo, hi = np.percentile(bs, [2.5, 97.5])
        else:
            est = lo = hi = np.nan
        sub_est = {}
        for which in ("disc", "macula"):
            v = np.array([sg for sg, (_, w) in zip(signed, eff) if w == which]) if len(signed) else np.array([])
            sub_est[which] = (round(v.mean(), 2) if len(v) >= MIN_CELL else np.nan, _cell(len(v)))
        rows.append(dict(
            metric=SHORT[m], n_GG_eyes=_cell(len(d0)), n_GB_eyes=_cell(len(signed)),
            noise_upper_bound_pct=round(single, 2),
            effect_if_disc_bad=sub_est["disc"][0], n_disc_bad=sub_est["disc"][1],
            effect_if_mac_bad=sub_est["macula"][0], n_mac_bad=sub_est["macula"][1],
            quality_effect_pct=round(est, 2), effect_ci_low=round(lo, 2),
            effect_ci_high=round(hi, 2), ad_effect_pct=ad,
            noise_bound_exceeds_ad=(bool(single >= abs(ad)) if np.isfinite(ad) and np.isfinite(single) else None),
            mimics_ad_significant=(bool(hi < 0 if ad < 0 else lo > 0)
                                   if np.isfinite(ad) and np.isfinite(est) else None)))
    return pd.DataFrame(rows), views


def same_view_analysis(out):
    rng = np.random.default_rng(SEED + 1)
    eyes = [e for e in _eye_table(out) if e["views"] in ("macula+macula", "disc+disc")]
    rows = []
    for m in METRICS:
        ad = AD_LITERATURE[m]["pct"]
        rep, eff = [], []
        for e in eyes:
            a, b = e["a"], e["b"]
            if pd.isna(a[m]) or pd.isna(b[m]):
                continue
            mean = (a[m] + b[m]) / 2
            if e["pair"] == "GG":
                rep.append(100 * (a[m] - b[m]) / mean)
            elif e["pair"] == "GB":
                bad, good = (a, b) if not a["good"] else (b, a)
                eff.append(100 * (bad[m] - good[m]) / mean)
        rep, eff = np.array(rep), np.array(eff)
        single = 1.96 * np.sqrt(np.mean(rep ** 2) / 2) if len(rep) >= MIN_CELL else np.nan
        if len(eff) >= MIN_CELL:
            est = eff.mean()
            lo, hi = np.percentile([rng.choice(eff, len(eff)).mean() for _ in range(N_BOOT)],
                                   [2.5, 97.5])
        else:
            est = lo = hi = np.nan
        rows.append(dict(
            metric=SHORT[m], n_GG_eyes=_cell(len(rep)), n_GB_eyes=_cell(len(eff)),
            retest_error_single_photo_pct=round(single, 2),
            quality_effect_pct=round(est, 2), effect_ci_low=round(lo, 2),
            effect_ci_high=round(hi, 2), ad_effect_pct=ad,
            retest_error_exceeds_ad=(bool(single >= abs(ad))
                                     if np.isfinite(ad) and np.isfinite(single) else None),
            mimics_ad_significant=(bool(hi < 0 if ad < 0 else lo > 0)
                                   if np.isfinite(ad) and np.isfinite(est) else None)))
    return pd.DataFrame(rows)


def am_vs_expert(out):
    t = pd.crosstab(out["good"].map({True: "expert good", False: "expert bad"}),
                    out["am_grade"].fillna("no M1 grade"))
    return t.map(lambda n: _cell(n)) if hasattr(t, "map") else t.applymap(_cell)


def analyze(out=None):
    if out is None:
        out = pd.read_csv(os.path.join(PRIV, "step7_long.csv"), dtype={"stem": str})
    fail = failure_by_label(out)
    pairs, views = pair_analysis(out)
    grades = am_vs_expert(out)
    fail.to_csv(os.path.join(PRIV, "agg_failure.csv"), index=False)
    pairs.to_csv(os.path.join(PRIV, "agg_pairs.csv"), index=False)
    print("\n(a) AutoMorph failure by expert label (aggregate)\n", fail.to_string(index=False))
    print("\nAutoMorph M1 grade vs expert quality (counts)\n", grades.to_string())
    print("\nEye pairs by view combination (counts)\n",
          views.map(_cell).to_string())
    print("\n(b)+(c) Quality effect and noise floor (% ; disc-vs-macula DiD)\n",
          pairs.to_string(index=False))
    same = same_view_analysis(out)
    same.to_csv(os.path.join(PRIV, "agg_same_view.csv"), index=False)
    print("\n(b2)+(c2) SAME-VIEW pairs: direct quality effect + test-retest error (%)\n",
          same.to_string(index=False))
    return fail, pairs


def check_batches():
    man = pd.read_csv(os.path.join(PRIV, "manifest.csv"), dtype={"stem": str})
    back = {_safe(st): st for st in man["stem"].astype(str)}
    for folder in sorted(glob.glob(os.path.join(PRIV, PREFIX + "_*"))):
        b = os.path.basename(folder)
        if not os.path.exists(os.path.join(folder, "DONE")):
            print(f"{b}: not done")
            continue
        sent = int(open(os.path.join(folder, "DONE")).read().strip() or 0)
        g = _m1_grades(folder)
        graded = g["stem"].astype(str).map(back).dropna().nunique()
        f = sweep.load_features(folder)
        meas = f["Name"].map(_stem).astype(str).map(back).dropna().nunique() if len(f) else 0
        dup = int(len(f) - f["Name"].nunique()) if len(f) else 0
        print(f"{b}: sent={sent} | graded & matched={graded} | measured & matched={meas}"
              f" | duplicate names={dup}")
