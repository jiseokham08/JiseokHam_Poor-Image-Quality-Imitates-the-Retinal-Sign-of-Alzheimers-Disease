import os, glob, shutil
import cv2
import numpy as np
import pandas as pd

import sweep as S
import degradation_pipeline as dp
import blur_score as bs

POOL_DIR = "/content/eyepacs_pool"
DEFOCUS_SIGMAS = [0.5, 1.0, 1.5, 2.0, 3.5, 4.5, 5.5]
MOTION_KERNELS = [3, 5, 7, 13]
PREFIX = "phaseB"
AD_FD = 1.13
FD = "Fractal_dimension"
FD_RANGE = S.METRICS[FD]


def _jobs(stems):
    j = [(s, "defocusB", int(round(x * 10))) for s in stems for x in DEFOCUS_SIGMAS]
    j += [(s, "motionB", int(k)) for s in stems for k in MOTION_KERNELS]
    return j


def _stems():
    return pd.read_csv(os.path.join(S.DRIVE_ROOT, "selected_images.csv"))["stem"].astype(str).tolist()


def _src():
    return {os.path.splitext(os.path.basename(p))[0]: p for p in glob.glob(f"{POOL_DIR}/*")}


def _degrade(img, dtype, level, seed):
    if dtype == "defocusB":
        return dp.apply_defocus_blur(img, sigma=level / 10.0)
    rng = np.random.RandomState(seed)
    return dp.apply_motion_blur(img, kernel_size=int(level), angle=float(rng.uniform(0, 180)))


def check_setup():
    stems, src = _stems(), _src()
    missing = [s for s in stems if s not in src]
    print(f"selected images: {len(stems)} | found in pool: {len(stems) - len(missing)}")
    if missing:
        raise RuntimeError("Some selected images are not in the pool - re-download the EyePACS pool first.")
    sizes, diams = [], []
    for s in stems:
        im = S._read_rgb(src[s]); sizes.append(im.shape[:2])
        _, d, _ = bs.blur_score(im); diams.append(d)
    hs, ws = zip(*sizes)
    print(f"source image size (h x w): min {min(hs)}x{min(ws)}, max {max(hs)}x{max(ws)}")
    print(f"fundus diameter in pixels: median {np.nanmedian(diams):.0f} (min {np.nanmin(diams):.0f}, max {np.nanmax(diams):.0f})")
    print(f"Phase B will make {len(_jobs(stems))} images in {int(np.ceil(len(_jobs(stems)) / S.BATCH_SIZE))} batches")


def generate():
    stems, src = _stems(), _src()
    jobs = _jobs(stems)
    batches = [jobs[i:i + S.BATCH_SIZE] for i in range(0, len(jobs), S.BATCH_SIZE)]
    score_path = os.path.join(S.DRIVE_ROOT, "phaseB_blur_scores.csv")
    rows = []
    for s in stems:
        sc, d, n = bs.blur_score(S._read_rgb(src[s]))
        rows.append(dict(stem=s, type="clean", level=0, blur_score=sc, fundus_diam=d, n_edges=n))
    for b, batch in enumerate(batches):
        name = f"{PREFIX}_{b:02d}"
        img_dir = os.path.join(S.WORK_ROOT, name, "images")
        done = os.path.exists(os.path.join(S.DRIVE_ROOT, name, "DONE"))
        have = os.path.isdir(img_dir) and len(os.listdir(img_dir)) == len(batch)
        if not done and not have:
            shutil.rmtree(os.path.join(S.WORK_ROOT, name), ignore_errors=True)
            os.makedirs(img_dir)
        cache = {}
        for stem, dtype, level in batch:
            if stem not in cache:
                cache = {stem: S._read_rgb(src[stem])}
            out = _degrade(cache[stem], dtype, level, S._seed(stem, dtype, level))
            sc, d, n = bs.blur_score(out)
            rows.append(dict(stem=stem, type=dtype, level=level, blur_score=sc, fundus_diam=d, n_edges=n))
            if not done and not have:
                S._write_rgb(os.path.join(img_dir, S.encode_name(stem, dtype, level)), out)
    pd.DataFrame(rows).to_csv(score_path, index=False)
    print(f"{len(jobs)} degraded images in {len(batches)} batches | blur scores -> {score_path}")
    return [f"{PREFIX}_{b:02d}" for b in range(len(batches))]


def run():
    stems = _stems()
    n = int(np.ceil(len(_jobs(stems)) / S.BATCH_SIZE))
    for b in range(n):
        name = f"{PREFIX}_{b:02d}"
        img_dir = os.path.join(S.WORK_ROOT, name, "images")
        if not os.path.exists(os.path.join(S.DRIVE_ROOT, name, "DONE")) and not os.path.isdir(img_dir):
            raise RuntimeError(f"{name}: images missing in this session - run B.generate() first.")
        S.run_folder_once(name, [], copy_images=False)


def collect():
    stems = _stems()
    base = S.load_features(os.path.join(S.DRIVE_ROOT, "baseline"))
    base["stem"] = base["Name"].map(lambda x: S.decode_name(x)[0])
    base = base[base["stem"].isin(stems)].drop_duplicates("stem").set_index("stem")
    frames = [S.load_features(f) for f in sorted(glob.glob(os.path.join(S.DRIVE_ROOT, f"{PREFIX}_*")))]
    frames = [f for f in frames if len(f)]
    deg = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["Name"])
    parsed = deg["Name"].map(S.decode_name)
    deg["stem"] = parsed.map(lambda x: x[0]); deg["type"] = parsed.map(lambda x: x[1]); deg["level"] = parsed.map(lambda x: x[2])
    deg["valid_all6"] = S.valid_mask(deg) if len(deg) else False
    grid = pd.DataFrame(_jobs(stems), columns=["stem", "type", "level"])
    out = grid.merge(deg[["stem", "type", "level", "view", "valid_all6", FD, "Vessel_density"]], on=["stem", "type", "level"], how="left")
    out["measured"] = out["view"].notna()
    out["valid_all6"] = out["valid_all6"].fillna(False).astype(bool)
    fd = pd.to_numeric(out[FD], errors="coerce")
    out["fd_valid"] = fd.between(*FD_RANGE)
    clean = out["stem"].map(pd.to_numeric(base[FD], errors="coerce"))
    out["pct_FD"] = (100 * (fd - clean) / clean).where(out["fd_valid"])
    vd = pd.to_numeric(out["Vessel_density"], errors="coerce")
    out["pct_VD"] = 100 * (vd - out["stem"].map(pd.to_numeric(base["Vessel_density"], errors="coerce"))) / out["stem"].map(pd.to_numeric(base["Vessel_density"], errors="coerce"))
    sc = pd.read_csv(os.path.join(S.DRIVE_ROOT, "phaseB_blur_scores.csv"), dtype={"stem": str})
    out = out.merge(sc[["stem", "type", "level", "blur_score"]], on=["stem", "type", "level"], how="left")
    out = out.merge(sc[sc.type == "clean"][["stem", "blur_score"]].rename(columns={"blur_score": "clean_blur_score"}), on="stem", how="left")
    path = os.path.join(S.DRIVE_ROOT, "phaseB_long.csv"); out.to_csv(path, index=False)
    print(f"Saved {len(out)} rows -> {path} | measured {out.measured.mean():.1%} | FD valid {out.fd_valid.mean():.1%}")
    return out


def _safe(bias, lo, hi):
    return (abs(lo) < AD_FD) and (abs(hi) < AD_FD) and not (bias < 0 and abs(bias) >= AD_FD / 2)


def summarize(make_figure=True):
    d = pd.read_csv(os.path.join(S.DRIVE_ROOT, "phaseB_long.csv"), dtype={"stem": str})
    rows = []
    for (t, L), g in d.groupby(["type", "level"]):
        x = g.pct_FD.dropna(); n = len(x)
        bias = x.mean() if n else np.nan; sd = x.std(ddof=1) if n > 1 else np.nan
        lo, hi = (bias - 1.96 * sd, bias + 1.96 * sd) if n > 1 else (np.nan, np.nan)
        rows.append(dict(type=t, level=L, setting=(L / 10 if t == "defocusB" else L), n_images=len(g), n_fd_valid=n,
                         fail_pct=100 * (1 - g.fd_valid.mean()), bias_pct=bias, loa_low=lo, loa_high=hi,
                         median_blur_score=g.blur_score.median(), safe=bool(_safe(bias, lo, hi)) if n > 1 else None))
    summ = pd.DataFrame(rows).sort_values(["type", "level"])
    summ.to_csv(os.path.join(S.DRIVE_ROOT, "phaseB_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string(index=False))
    for t in summ.type.unique():
        s = summ[summ.type == t]; ok = s[s.safe == True]
        print(f"\n{t}: largest setting that is still safe = {ok.setting.max() if len(ok) else 'none tested'}")

    v = d.dropna(subset=["pct_FD", "blur_score"]).copy()
    cands = np.round(np.arange(v.blur_score.quantile(0.02), v.blur_score.quantile(0.98), 0.05), 2)
    best = None
    for T in cands:
        g = v[v.blur_score <= T]
        if len(g) < 30:
            continue
        b, sdev = g.pct_FD.mean(), g.pct_FD.std(ddof=1)
        if _safe(b, b - 1.96 * sdev, b + 1.96 * sdev):
            best = (T, len(g), b, b - 1.96 * sdev, b + 1.96 * sdev)
    if best:
        print(f"\nQuality gate candidate: keep photos with blur score <= {best[0]:.2f} "
              f"({best[1]} of {len(v)} images pass; FD bias {best[2]:+.2f}%, limits of agreement {best[3]:+.2f} to {best[4]:+.2f}%)")
    else:
        print("\nNo blur-score threshold met the safety rule with at least 30 images.")
    print(f"clean images: median blur score {d.clean_blur_score.median():.2f}")
    pd.DataFrame([dict(threshold=best[0], n_pass=best[1], n_total=len(v), bias_pct=best[2], loa_low=best[3], loa_high=best[4])] if best else []).to_csv(
        os.path.join(S.DRIVE_ROOT, "phaseB_gate.csv"), index=False)

    if make_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
        for ax, t, lab in zip(axs, ["defocusB", "motionB"], ["Defocus blur, sigma (px)", "Motion blur, kernel length (px)"]):
            s = summ[summ.type == t]
            ax.axhspan(-AD_FD, AD_FD, color="#f47230", alpha=0.15, lw=0)
            ax.axhline(0, color="k", lw=0.8)
            ax.fill_between(s.setting, s.loa_low, s.loa_high, color="#84b9f3", alpha=0.6, lw=0)
            ax.plot(s.setting, s.bias_pct, "o-", color="#1757ac")
            ax.set_xlabel(lab); ax.set_ylabel("Change in fractal dimension (%)")
        fig.tight_layout()
        os.makedirs(os.path.join(S.DRIVE_ROOT, "results"), exist_ok=True)
        fig.savefig(os.path.join(S.DRIVE_ROOT, "results", "fig_phaseB_dose_response.png"), dpi=200)
        plt.close(fig)
        print("figure -> results/fig_phaseB_dose_response.png")
    return summ
