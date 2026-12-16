"""
Make small labeled test files from other devices (never from the training device).

Run:  python make_test_files.py --devices 2 3 4
Creates in ./tests:  deviceN_test.csv (with true labels) and
                     deviceN_test_unlabeled.csv (same rows, no label column)
"""
import argparse
import glob
import os

from common import LABEL_COL, class_from_filename, EXCLUDE_CLASSES, load_device

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data")
ap.add_argument("--devices", type=int, nargs="+", default=list(range(2, 10)))
ap.add_argument("--rows-per-class", type=int, default=200)
ap.add_argument("--train-device", type=int, default=1)
ap.add_argument("--out", default="tests")
args = ap.parse_args()

os.makedirs(args.out, exist_ok=True)
for dev in args.devices:
    if dev == args.train_device:
        print(f"Skipping device {dev}: it is the TRAINING device, not a fair test.")
        continue
    files = glob.glob(os.path.join(args.data_dir, "**", f"{dev}.*.csv"), recursive=True)
    if not files:
        print(f"Device {dev}: no files found, skipped.")
        continue
    source_dirs = {os.path.dirname(path) for path in files}
    if len(source_dirs) != 1:
        raise ValueError(f"Device {dev} files were found in multiple directories: "
                         f"{', '.join(sorted(source_dirs))}")
    source_dir = source_dirs.pop()
    classes = sorted(class_from_filename(f) for f in files)
    skipped = [c for c in classes if c in EXCLUDE_CLASSES]
    print(f"\nDevice {dev}: found {len(classes)} traffic types"
          + (f" (leaving out {', '.join(skipped)})" if skipped else ""))
    all_classes = {"benign", "gafgyt.combo", "gafgyt.junk", "gafgyt.scan", "mirai.ack",
                   "mirai.scan", "mirai.syn", "mirai.udp", "mirai.udpplain"}
    lacking = sorted(all_classes - set(classes))
    if lacking:
        print(f"  Missing on this device (the test file will not contain them): {lacking}")
    df = load_device(source_dir, dev, args.rows_per_class, seed=7, verbose=False)
    df = df.sample(frac=1, random_state=7).reset_index(drop=True)
    labeled = os.path.join(args.out, f"device{dev}_test.csv")
    unlabeled = os.path.join(args.out, f"device{dev}_test_unlabeled.csv")
    df.to_csv(labeled, index=False)
    df.drop(columns=[LABEL_COL]).to_csv(unlabeled, index=False)
    print(f"  wrote {labeled} ({len(df)} rows) and {unlabeled}")
    print(df[LABEL_COL].value_counts().to_string())
