import glob
import os
import shutil

import cv2
import numpy as np
import pandas as pd
from scipy import stats

import blur_score as bs
import sweep as S
import validate_mbrset as V

SRC = "/content/drive/MyDrive/NeuroLens/visoscope_reference"
OUT = "/content/drive/MyDrive/NeuroLens/visoscope_automorph"
WORK = "/content/viso_run"
EXT = (".jpg", ".jpeg", ".png")
METRICS = S.METRICS


def _images():
    return sorted(p for p in glob.glob(SRC + "/**/*", recursive=True) if p.lower().endswith(EXT))


def run():
    ps = _images()
    print("visoScope photographs found:", len(ps))
    if not ps:
        raise RuntimeError("no photographs found in " + SRC)
    if os.path.exists(os.path.join(OUT, "DONE")):
        print("already done - skipped (delete the DONE file in the results folder to run again)")
        return
    if not os.path.exists(os.path.join(S.AUTOMORPH_DIR, "run.sh")):
        raise RuntimeError("AutoMorph is not installed in this session - run the install cells and the fix cell first.")
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "images"))
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for i, p in enumerate(ps):
        safe = f"v{i:03d}"
        shutil.copy(p, os.path.join(WORK, "images", safe + os.path.splitext(p)[1].lower()))
        sc, d, _ = bs.blur_score(cv2.imread(p, cv2.IMREAD_COLOR))
        rows.append(dict(safe=safe, original=os.path.basename(p), blur_score=sc, fundus_diam=d))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "names_and_blur.csv"), index=False)
    print("running AutoMorph on", len(ps), "photographs ...", flush=True)
    rc = V.run_automorph_forced(WORK, os.path.join(WORK, "automorph.log"))
    S.save_batch_results(WORK, OUT)
    if rc == 0 and glob.glob(os.path.join(WORK, "Results", "M3", "*_Features.csv")):
        open(os.path.join(OUT, "DONE"), "w").write(str(len(ps)))
        print("done ->", OUT)
    else:
        print("FAILED (return code", rc, ") - the log is in", OUT)


def load():
    names = pd.read_csv(os.path.join(OUT, "names_and_blur.csv"))
    q = pd.read_csv(os.path.join(OUT, "M1_results_ensemble.csv"))
    q["safe"] = q["Name"].map(lambda s: os.path.basename(str(s)).split(".")[0])
    q["accepted"] = (q["Prediction"] == 0) | ((q["Prediction"] == 1) & (q["softmax_bad"] < 0.25))
    feat = S.load_features(OUT)
    feat["safe"] = feat["Name"].map(lambda s: os.path.basename(str(s)).split(".")[0])
    for m, (lo, hi) in METRICS.items():
        v = pd.to_numeric(feat[m], errors="coerce")
        feat[m] = v.where(v.between(lo, hi))
    feat.loc[feat["CRAE_Knudtson_zone_b"].isna() | feat["CRVE_Knudtson_zone_b"].isna(), "AVR_Knudtson_zone_b"] = np.nan
    df = names.merge(q[["safe", "Prediction", "softmax_bad", "accepted"]].drop_duplicates("safe"), on="safe", how="left")
    df = df.merge(feat[["safe", "view"] + list(METRICS)].drop_duplicates("safe"), on="safe", how="left")
    df["normal"] = df["original"].str.lower().str.contains("normal")
    return df


def summarize():
    df = load()
    df.to_csv(os.path.join(OUT, "viso_am_long_colab.csv"), index=False)
    fdc, vdc = "Fractal_dimension", "Vessel_density"
    print("photographs:", len(df), "| quality grades (0 good, 1 usable, 2 reject):", df["Prediction"].value_counts().sort_index().to_dict(),
          "| accepted by AutoMorph:", int(df["accepted"].sum()))
    print("measured after the bypass:", int(df["view"].notna().sum()), "| views:", df["view"].value_counts().to_dict())
    print("valid values:", {S_: int(df[m].notna().sum()) for m, S_ in zip(METRICS, ["FD", "VD", "TortD", "CRAE", "CRVE", "AVR"])},
          "| all six valid:", int(df[list(METRICS)].notna().all(axis=1).sum()))
    fd, vd = df[fdc].dropna(), df[vdc].dropna()
    print("FD: n %d, median %.3f, q1 %.3f, q3 %.3f, mean %.3f, sd %.3f, min %.3f, max %.3f" %
          (len(fd), fd.median(), fd.quantile(.25), fd.quantile(.75), fd.mean(), fd.std(ddof=1), fd.min(), fd.max()))
    print("vessel density: n %d, median %.4f, q1 %.4f, q3 %.4f" % (len(vd), vd.median(), vd.quantile(.25), vd.quantile(.75)))
    ok = df.dropna(subset=[fdc, "blur_score"])
    rho, p = stats.spearmanr(ok["blur_score"], ok[fdc])
    print("Spearman, blur score vs FD: rho %.3f, p %.2g, n %d" % (rho, p, len(ok)))
    med = ok["blur_score"].median()
    a, b = ok.loc[ok["blur_score"] <= med, fdc], ok.loc[ok["blur_score"] > med, fdc]
    print("median FD, sharper half %.3f (n %d) | blurrier half %.3f (n %d)" % (a.median(), len(a), b.median(), len(b)))
    nm = df[df["normal"]]
    print("eyes labelled normal: n %d, FD values:" % len(nm), [round(float(x), 3) for x in nm[fdc].dropna()])
    print("ROWS_BEGIN")
    for r in df.itertuples():
        print("|".join([r.safe, r.original, "%s" % r.Prediction, "%.4f" % r.softmax_bad, str(r.view),
                        "%.5f" % getattr(r, fdc), "%.5f" % getattr(r, vdc), "%.4f" % r.blur_score]))
    print("ROWS_END")
    print("CHECK fd_sum %.5f vd_sum %.5f blur_sum %.4f" % (df[fdc].sum(), df[vdc].sum(), df["blur_score"].sum()))
