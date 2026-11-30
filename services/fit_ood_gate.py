"""Step 6 (optional): fit the 'is this a chest X-ray?' warning gate on the model's own features.

    python -m ml.fit_ood_gate --run runs/xray_v1 --data data [--negatives folder_of_non_cxr_images]
Writes runs/xray_v1/ood_gate.npz (+ ood_report.json). The service adds the warning 'possibly_not_chest_xray'
when the distance is above the threshold. It is a WARNING, not a block: a genuine X-ray from another scanner or
population can also trigger it, so re-check the rates on your external images.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml import common as C
from ml import ml_utils as U


def _synthetic_negatives(n=20, size=320, seed=0):
    rng = np.random.RandomState(seed)
    out = {"noise": [], "blank": [], "gradient": [], "checker": [], "blobs": []}
    yy, xx = np.mgrid[0:size, 0:size]
    for i in range(n):
        out["noise"].append((rng.rand(size, size) * 255).astype(np.uint8))
        out["blank"].append(np.full((size, size), rng.randint(0, 255), np.uint8))
        out["gradient"].append(((xx / size) * 255).astype(np.uint8))
        out["checker"].append((((xx // 16 + yy // 16) % 2) * 255).astype(np.uint8))
        cx, cy = rng.randint(60, size - 60, 2)
        out["blobs"].append((np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 40 ** 2)) * 255).astype(np.uint8))
    return out


@torch.no_grad()
def feats_of_images(model, imgs, dev):
    xs = np.stack([C.preprocess(i) for i in imgs])
    return model.backbone.features2(torch.from_numpy(xs).to(dev)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xray_v1"); ap.add_argument("--data", default="data"); ap.add_argument("--root")
    ap.add_argument("--n-train", type=int, default=2000); ap.add_argument("--percentile", type=float, default=99.0)
    ap.add_argument("--negatives", help="folder with images that are NOT chest X-rays (optional)")
    a = ap.parse_args()
    run, dev = Path(a.run), C.get_device()
    sp = C.load_data(a.data, a.root)
    model = C.load_ft(run / "ckpt_stage2.pt", dev)

    tr = sp["train"].sample(min(a.n_train, len(sp["train"])), random_state=0)
    f = lambda df: C.get_features(model, C.make_loader(df, False, 64, workers=0), dev)
    f_tr, f_va, f_te = f(tr), f(sp["val"]), f(sp["test"])
    mean, prec = U.fit_gaussian(f_tr)
    d_va = U.mahalanobis(f_va, mean, prec)
    thr = float(np.percentile(d_va, a.percentile))                          # threshold from held-out validation
    rate = lambda d: float((d > thr).mean())
    report = {"threshold": thr, "percentile_on_val": a.percentile, "n_fit": len(tr),
              "flag_rate_val": rate(d_va), "flag_rate_test": rate(U.mahalanobis(f_te, mean, prec))}
    for k, imgs in _synthetic_negatives().items():
        report[f"flag_rate_synthetic_{k}"] = rate(U.mahalanobis(feats_of_images(model, imgs, dev), mean, prec))
    if a.negatives:
        imgs = [C.load_gray(p) for p in sorted(Path(a.negatives).rglob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        if imgs:
            ds = np.concatenate([U.mahalanobis(feats_of_images(model, imgs[i:i + 32], dev), mean, prec) for i in range(0, len(imgs), 32)])
            report["flag_rate_your_negatives"] = rate(ds); report["n_your_negatives"] = len(imgs)
    np.savez(run / "ood_gate.npz", mean=mean, prec=prec, threshold=np.float64(thr))
    (run / "ood_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("\nWant: flag_rate_test ~ 1-2%, synthetic/non-CXR close to 100%. Then re-check on the external X-rays.")


if __name__ == "__main__":
    main()
