"""One-off: merge the two raw UCI files into the single CSV that ingestion reads.

    secom.data          590 space-separated signals per wafer (NaN = missing)
    secom_labels.data   label (-1 pass / 1 fail) and "dd/mm/yyyy HH:MM:SS" timestamp
        → secom.csv     wafer_id, timestamp (ISO), label, f000 … f589

The two files are joined on row position; wafer_id is assigned in file order.
"""
import argparse
from pathlib import Path

import pandas as pd

import config
from pipeline.ingest import feature_names


def merge(features_path: Path, labels_path: Path) -> pd.DataFrame:
    X = pd.read_csv(features_path, sep=" ", header=None, na_values="NaN")
    lab = pd.read_csv(labels_path, sep=" ", header=None, names=["label", "timestamp"])
    if len(X) != len(lab):
        raise SystemExit(f"row count mismatch: features {len(X)} vs labels {len(lab)}")
    X.columns = feature_names(X.shape[1])
    ids = pd.DataFrame({
        "wafer_id": [f"W{i:04d}" for i in range(1, len(X) + 1)],
        "timestamp": pd.to_datetime(lab["timestamp"], format="%d/%m/%Y %H:%M:%S"),
        "label": lab["label"],
    })
    return pd.concat([ids, X], axis=1)


if __name__ == "__main__":
    raw = config.DATA_DIR / "secom"
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path, default=raw / "secom.data")
    ap.add_argument("--labels", type=Path, default=raw / "secom_labels.data")
    ap.add_argument("--out", type=Path, default=config.SOURCES["data"])
    args = ap.parse_args()
    df = merge(args.features, args.labels)
    df.to_csv(args.out, index=False, date_format="%Y-%m-%d %H:%M:%S", float_format="%.10g")
    print(f"wrote {args.out}: {len(df)} wafers × {df.shape[1] - 3} signals")
