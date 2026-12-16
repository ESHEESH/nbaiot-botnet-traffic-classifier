"""Shared helpers for the N-BaIoT deployment project."""
import glob
import os

import pandas as pd

EXCLUDE_CLASSES = ["gafgyt.tcp", "gafgyt.udp"]   # too few distinct rows (see report)
LABEL_COL = "traffic_type"


def class_from_filename(path):
    """'2.mirai.syn.csv' -> 'mirai.syn',  '2.benign.csv' -> 'benign'."""
    parts = os.path.basename(path).replace(".csv", "").split(".")
    return "benign" if parts[1] == "benign" else f"{parts[1]}.{parts[2]}"


def load_device(data_dir, device, rows_per_class, seed, verbose=True):
    """Read one device's CSVs: drop duplicate rows per file, sample, label by file name."""
    files = sorted(glob.glob(os.path.join(data_dir, f"{device}.*.csv")))
    if not files:
        raise FileNotFoundError(f"No files match {device}.*.csv in {data_dir!r}")
    frames = []
    for path in files:
        cls = class_from_filename(path)
        if cls in EXCLUDE_CLASSES:
            continue
        df = pd.read_csv(path, dtype="float32").drop_duplicates()
        df = df.sample(n=min(rows_per_class, len(df)), random_state=seed).copy()
        df[LABEL_COL] = cls
        frames.append(df)
        if verbose:
            print(f"  {os.path.basename(path):<24} unique rows used: {len(df):>6}")
    return pd.concat(frames, ignore_index=True)
