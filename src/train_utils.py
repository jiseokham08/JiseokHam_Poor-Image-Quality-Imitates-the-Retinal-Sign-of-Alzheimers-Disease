import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from degradation_pipeline import preprocess_image, degrade_image


class FundusDataset(Dataset):
    def __init__(self, df, img_dir, severity=None, ext=".jpg", seed_offset=0):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.severity = severity
        self.ext = ext
        self.seed_offset = seed_offset

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = os.path.join(self.img_dir, row["image"] + self.ext)

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.severity is not None and self.severity > 0:
            img = degrade_image(img, self.severity, seed=idx + self.seed_offset)

        arr = preprocess_image(img, normalize=True)

        tensor = torch.from_numpy(arr.transpose(2, 0, 1)).float()
        label = torch.tensor(int(row["label"]), dtype=torch.long)

        return tensor, label


def compute_class_weights(df, num_classes=2):
    counts = np.bincount(df["label"].to_numpy(), minlength=num_classes)
    counts = np.maximum(counts, 1)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float)


def build_param_groups(model, head_lr=1e-3, backbone_lr=1e-5,
                       freeze_blocks_up_to=18):
    head_params, backbone_params, frozen = [], [], 0

    for name, param in model.named_parameters():
        if name.startswith("head") or name.startswith("fc_norm"):
            head_params.append(param)
            continue

        should_freeze = False
        if name.startswith("patch_embed") or name in ("cls_token", "pos_embed"):
            should_freeze = True
        elif name.startswith("blocks."):
            block_idx = int(name.split(".")[1])
            if block_idx < freeze_blocks_up_to:
                should_freeze = True

        if should_freeze:
            param.requires_grad = False
            frozen += param.numel()
        else:
            backbone_params.append(param)

    trainable_head = sum(p.numel() for p in head_params)
    trainable_backbone = sum(p.numel() for p in backbone_params)

    print(f"Frozen params:            {frozen:,}")
    print(f"Trainable backbone:       {trainable_backbone:,}  (lr={backbone_lr})")
    print(f"Trainable head:           {trainable_head:,}  (lr={head_lr})")

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params, "lr": head_lr},
    ]
