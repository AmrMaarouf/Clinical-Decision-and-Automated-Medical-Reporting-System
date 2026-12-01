"""Step 1: download Kaggle Chest X-Ray (Pneumonia), build the manifest, split BY PATIENT.

    python -m ml.prepare_data --out data
    python -m ml.prepare_data --out data --root /path/to/chest_xray_folder      # already downloaded
    python -m ml.prepare_data --out data --reuse-splits splits.json            # keep an older split
"""
import argparse
import json
from pathlib import Path

from ml import ml_utils as U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--root", help="folder that contains NORMAL/ and PNEUMONIA/ folders (searched recursively)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-splits", help="existing splits.json ({'train': [file names], 'val': ..., 'test': ...})")
    a = ap.parse_args()

    root = a.root
    if root is None:
        import kagglehub                                         # needs a Kaggle login the first time
        root = kagglehub.dataset_download("paultimothymooney/chest-xray-pneumonia")
    root = Path(root)

    df = U.build_manifest(root)
    if df.empty:
        raise SystemExit(f"no NORMAL/PNEUMONIA images found under {root}")
    print(f"{len(df)} images | {df['patient'].nunique()} patients | {df['label'].value_counts().to_dict()}")

    if a.reuse_splits:
        parts = U.split_from_names(df, json.loads(Path(a.reuse_splits).read_text()))
    else:
        parts = U.patient_split(df, seed=a.seed)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k, v in parts.items():
        df.loc[v.index, "split"] = k
        print(f"{k:5s} {len(v):5d}  {v['label'].value_counts().to_dict()}  patients={v['patient'].nunique()}")
    df = df.dropna(subset=["split"])
    df.to_csv(out / "manifest.csv", index=False)
    (out / "meta.json").write_text(json.dumps({"root": str(root.resolve()), "seed": a.seed}, indent=1))
    (out / "splits.json").write_text(json.dumps(
        {"seed": a.seed, **{k: v["name"].tolist() for k, v in parts.items()}}))
    print(f"saved: {out}/manifest.csv, meta.json, splits.json  (no patient appears in two sets)")


if __name__ == "__main__":
    main()
