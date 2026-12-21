import numpy as np
import pandas as pd


REFERABLE_THRESHOLD = 2


def map_to_binary(df, threshold=REFERABLE_THRESHOLD):
    df = df.copy()
    df["label"] = (df["level"] >= threshold).astype(int)
    return df


def extract_patient_id(df):
    df = df.copy()
    df["patient_id"] = df["image"].str.split("_").str[0]
    return df


def patient_level_split(df, train_frac=0.7, val_frac=0.15, seed=42):
    df = extract_patient_id(df)

    patient_labels = df.groupby("patient_id")["label"].max()
    patients = patient_labels.index.to_numpy()
    has_referable = patient_labels.to_numpy()

    rng = np.random.default_rng(seed)

    train_ids, val_ids, test_ids = [], [], []

    for cls in [0, 1]:
        cls_patients = patients[has_referable == cls]
        cls_patients = rng.permutation(cls_patients)
        n = len(cls_patients)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_ids.extend(cls_patients[:n_train])
        val_ids.extend(cls_patients[n_train:n_train + n_val])
        test_ids.extend(cls_patients[n_train + n_val:])

    train_ids, val_ids, test_ids = set(train_ids), set(val_ids), set(test_ids)

    train_df = df[df["patient_id"].isin(train_ids)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_ids)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_ids)].reset_index(drop=True)

    return train_df, val_df, test_df


def verify_no_patient_leakage(train_df, val_df, test_df):
    train_p = set(train_df["patient_id"])
    val_p = set(val_df["patient_id"])
    test_p = set(test_df["patient_id"])

    overlaps = {
        "train/val": train_p & val_p,
        "train/test": train_p & test_p,
        "val/test": val_p & test_p,
    }

    for name, overlap in overlaps.items():
        if overlap:
            raise AssertionError(
                f"PATIENT LEAKAGE in {name}: {len(overlap)} shared patients. "
                f"Example ids: {list(overlap)[:5]}"
            )
    return True


def subset_by_patients(df, n_images_target, seed=42):
    df = extract_patient_id(df)
    patient_labels = df.groupby("patient_id")["label"].max()
    patients = patient_labels.index.to_numpy()
    has_referable = patient_labels.to_numpy()

    rng = np.random.default_rng(seed)
    n_patients_target = max(1, n_images_target // 2)

    chosen = []
    for cls in [0, 1]:
        cls_patients = rng.permutation(patients[has_referable == cls])
        frac = (has_referable == cls).sum() / len(patients)
        take = int(round(n_patients_target * frac))
        chosen.extend(cls_patients[:take])

    return df[df["patient_id"].isin(set(chosen))].reset_index(drop=True)


def report_split(name, df):
    n_img = len(df)
    n_pat = df["patient_id"].nunique()
    n_pos = int(df["label"].sum())
    pct = 100 * n_pos / n_img if n_img else 0
    print(f"{name:<8} {n_img:>7,} images  {n_pat:>6,} patients  "
          f"{n_pos:>6,} referable ({pct:.1f}%)")
