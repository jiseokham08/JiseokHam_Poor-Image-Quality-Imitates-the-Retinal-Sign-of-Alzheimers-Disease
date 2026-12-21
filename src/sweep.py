import os
import glob
import shutil
import subprocess
import zlib

import cv2
import numpy as np
import pandas as pd

import device_artifacts as da


AUTOMORPH_DIR = "/content/AutoMorph"
WORK_ROOT = "/content/sweep"
DRIVE_ROOT = "/content/drive/MyDrive/NeuroLens/sweep_phaseA"

PHASE_A_TYPES = [t for t in da.DEGRADATION_TYPES if t != "vignetting"]
PHASE_A_LEVELS = [2, 4]
BATCH_SIZE = 80

METRICS = {
    "Fractal_dimension":      (1.0, 2.0),
    "Vessel_density":         (0.0, 0.5),
    "Tortuosity_density":     (0.0, 2.0),
    "CRAE_Knudtson_zone_b":   (20.0, 400.0),
    "CRVE_Knudtson_zone_b":   (20.0, 500.0),
    "AVR_Knudtson_zone_b":    (0.3, 1.5),
}

SEP = "__"


def _seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def _read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write_rgb(path, img):
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def encode_name(stem, dtype, level):
    return f"{stem}{SEP}{dtype}{SEP}L{level}.png"


def decode_name(name):
    base = os.path.splitext(os.path.basename(str(name)))[0]
    parts = base.split(SEP)
    if len(parts) == 3 and parts[2].startswith("L"):
        return parts[0], parts[1], int(parts[2][1:])
    return base, "clean", 0


def run_automorph(data_dir, log_path):
    cmd = f"""
    eval "$(conda shell.bash hook)"
    source activate automorph
    unset PYTHONPATH
    export MPLBACKEND=Agg
    export AUTOMORPH_DATA="{data_dir}"
    cd "{AUTOMORPH_DIR}"
    python generate_resolution.py
    sh run.sh
    """
    with open(log_path, "w") as log:
        return subprocess.run(["bash", "-c", cmd], stdout=log,
                              stderr=subprocess.STDOUT).returncode


def save_batch_results(data_dir, drive_dir):
    os.makedirs(drive_dir, exist_ok=True)
    for f in glob.glob(f"{data_dir}/Results/M3/*.csv"):
        shutil.copy(f, drive_dir)
    for f in glob.glob(f"{data_dir}/Results/M1/*.csv"):
        shutil.copy(f, os.path.join(drive_dir, "M1_" + os.path.basename(f)))
    for f in glob.glob(f"{data_dir}/*.log"):
        shutil.copy(f, drive_dir)


def run_folder_once(name, image_paths, copy_images=True):
    drive_dir = os.path.join(DRIVE_ROOT, name)
    if os.path.exists(os.path.join(drive_dir, "DONE")):
        print(f"[{name}] already done - skipped")
        return True
    data_dir = os.path.join(WORK_ROOT, name)
    img_dir = os.path.join(data_dir, "images")
    if copy_images:
        shutil.rmtree(data_dir, ignore_errors=True)
        os.makedirs(img_dir)
        for p in image_paths:
            shutil.copy(p, img_dir)
    n = len(os.listdir(img_dir))
    print(f"[{name}] running AutoMorph on {n} images ...", flush=True)
    rc = run_automorph(data_dir, os.path.join(data_dir, "automorph.log"))
    ok = (rc == 0 and os.path.exists(f"{data_dir}/Results/M3/Macular_Features.csv"))
    save_batch_results(data_dir, drive_dir)
    if ok:
        open(os.path.join(drive_dir, "DONE"), "w").write(str(n))
        shutil.rmtree(data_dir, ignore_errors=True)
        print(f"[{name}] done -> {drive_dir}")
    else:
        print(f"[{name}] FAILED (return code {rc}); log saved to {drive_dir}")
    return ok


def load_features(folder):
    frames = []
    for fname, view in [("Macular_Features.csv", "macula"),
                        ("Disc_Features.csv", "disc")]:
        p = os.path.join(folder, fname)
        if os.path.exists(p):
            df = pd.read_csv(p)
            if len(df):
                df["view"] = view
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def valid_mask(df):
    ok = pd.Series(True, index=df.index)
    for col, (lo, hi) in METRICS.items():
        v = pd.to_numeric(df.get(col), errors="coerce")
        ok &= v.between(lo, hi)
    return ok


def run_baseline(pool_dir):
    paths = sorted(glob.glob(f"{pool_dir}/*.jpg") + glob.glob(f"{pool_dir}/*.png"))
    return run_folder_once("baseline", paths)


def select_images(n=40):
    base = load_features(os.path.join(DRIVE_ROOT, "baseline"))
    base["stem"] = base["Name"].map(lambda x: decode_name(x)[0])
    good = base[valid_mask(base)].sort_values("stem")
    print(f"Baseline: {len(base)} measured, {len(good)} with all metrics valid")
    chosen = good["stem"].tolist()[:n]
    if len(chosen) < n:
        print(f"WARNING: only {len(chosen)} usable images - enlarge the pool")
    pd.Series(chosen, name="stem").to_csv(
        os.path.join(DRIVE_ROOT, "selected_images.csv"), index=False)
    return chosen


def generate_batches(pool_dir, stems, types=PHASE_A_TYPES,
                     levels=PHASE_A_LEVELS, batch_size=BATCH_SIZE):
    jobs = [(s, t, L) for s in stems for t in types for L in levels]
    batches = [jobs[i:i + batch_size] for i in range(0, len(jobs), batch_size)]
    src = {os.path.splitext(os.path.basename(p))[0]: p
           for p in glob.glob(f"{pool_dir}/*")}
    for b, batch in enumerate(batches):
        name = f"batch_{b:02d}"
        if os.path.exists(os.path.join(DRIVE_ROOT, name, "DONE")):
            continue
        img_dir = os.path.join(WORK_ROOT, name, "images")
        if os.path.isdir(img_dir) and len(os.listdir(img_dir)) == len(batch):
            continue
        shutil.rmtree(os.path.join(WORK_ROOT, name), ignore_errors=True)
        os.makedirs(img_dir)
        cache = {}
        for stem, dtype, level in batch:
            if stem not in cache:
                cache = {stem: _read_rgb(src[stem])}
            out = da.degrade_single(cache[stem], dtype, level,
                                    seed=_seed(stem, dtype, level))
            _write_rgb(os.path.join(img_dir, encode_name(stem, dtype, level)), out)
    print(f"{len(jobs)} degraded images in {len(batches)} batches of <= {batch_size}")
    return [f"batch_{b:02d}" for b in range(len(batches))]


def run_batches(batch_names):
    for name in batch_names:
        run_folder_once(name, [], copy_images=False)


def collect():
    base = load_features(os.path.join(DRIVE_ROOT, "baseline"))
    base["stem"] = base["Name"].map(lambda x: decode_name(x)[0])
    stems = pd.read_csv(os.path.join(DRIVE_ROOT, "selected_images.csv"))["stem"]
    base = base[base["stem"].isin(stems)].set_index("stem")

    rows = []
    for folder in sorted(glob.glob(os.path.join(DRIVE_ROOT, "batch_*"))):
        df = load_features(folder)
        if len(df):
            rows.append(df)
    deg = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Name"])
    parsed = deg["Name"].map(decode_name)
    deg["stem"] = parsed.map(lambda x: x[0])
    deg["type"] = parsed.map(lambda x: x[1])
    deg["level"] = parsed.map(lambda x: x[2])
    deg["valid"] = valid_mask(deg)

    grid = pd.MultiIndex.from_product(
        [stems, PHASE_A_TYPES, PHASE_A_LEVELS], names=["stem", "type", "level"]
    ).to_frame(index=False)
    keep = ["stem", "type", "level", "view", "valid"] + list(METRICS)
    out = grid.merge(deg[keep], on=["stem", "type", "level"], how="left")
    out["measured"] = out["view"].notna()
    out["valid"] = out["valid"].fillna(False).astype(bool)

    for col in METRICS:
        clean = out["stem"].map(pd.to_numeric(base[col], errors="coerce"))
        val = pd.to_numeric(out[col], errors="coerce").where(out["valid"])
        out[f"pct_{col}"] = 100 * (val - clean) / clean

    path = os.path.join(DRIVE_ROOT, "phaseA_long.csv")
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} rows -> {path}")
    print(f"Measured: {out['measured'].mean():.1%} | all metrics valid: {out['valid'].mean():.1%}")
    return out


def status():
    done = sorted(os.path.basename(os.path.dirname(p))
                  for p in glob.glob(os.path.join(DRIVE_ROOT, "*", "DONE")))
    print(f"Finished: {len(done)} -> {done}")
    return done
