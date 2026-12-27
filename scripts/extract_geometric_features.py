"""CLI script to extract all 43 PVWMH and 43 DWML intensity-free, atrophy-free geometric
descriptors from standardized 3.0 x 0.9375 x 0.9375 mm RAS mask volumes (.npz).
"""
import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from explainable_fazekas.feature_extraction import extract_scan_features


def _process_one(fpath: str) -> dict:
    sid = os.path.splitext(os.path.basename(fpath))[0]
    z = np.load(fpath)
    brain = z["brain"] > 0
    wml = z["wml"] > 0
    vdist = z["vdist"].astype(np.float32) if "vdist" in z else None
    vent = (z["vent"] > 0) if "vent" in z else None
    feats = extract_scan_features(brain=brain, wml=wml, vdist=vdist, vent=vent)
    feats["id"] = sid
    return feats


def main():
    ap = argparse.ArgumentParser(description="Extract 43 PVWMH + 43 DWML geometric descriptors.")
    ap.add_argument("--input_dir", required=True, help="Directory of standardized .npz volumes")
    ap.add_argument("--output_csv", required=True, help="Destination CSV file path")
    ap.add_argument("--workers", type=int, default=4, help="Number of parallel worker processes")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.npz")))
    if not files:
        raise FileNotFoundError(f"No .npz volumes found in {args.input_dir}")

    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        rows = list(pool.map(_process_one, files))

    df = pd.DataFrame(rows)
    cols = ["id"] + [c for c in df.columns if c != "id"]
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    df[cols].to_csv(args.output_csv, index=False)
    print(f"Extracted geometric descriptors for {len(df)} scans -> {args.output_csv}")


if __name__ == "__main__":
    main()
