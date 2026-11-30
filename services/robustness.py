"""Step 4: sanity checks. (a) service == training code, (b) border-masking ablation, (c) 20 Grad-CAM images to review.

    python -m ml.robustness --run runs/xray_v1 --data data
Run `ml.evaluate` first (needs calibration.json and test_predictions.csv in the run folder).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml import common as C
from ml import ml_utils as U
from src import inference as inf


@torch.no_grad()
def masked_logits(model, df, frac, dev, bs=32):
    out, paths = [], df["path"].tolist()
    for s in range(0, len(paths), bs):
        xs = [U.mask_border(C.preprocess(C.load_gray(p)), frac) for p in paths[s:s + bs]]
        out.append(model(torch.from_numpy(np.stack(xs)).to(dev)).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xray_v1"); ap.add_argument("--data", default="data"); ap.add_argument("--root")
    ap.add_argument("--n-review", type=int, default=20)
    a = ap.parse_args()
    run, dev = Path(a.run), C.get_device()
    te = C.load_data(a.data, a.root)["test"]
    y = te["y"].values
    cal = json.loads((run / "calibration.json").read_text())
    model = C.load_ft(run / "ckpt_stage2.pt", dev)
    eng = inf.Engine(run / "ckpt_stage2.pt", run / "calibration.json", ood_path=(run / "ood_gate.npz"))

    # (a) the service must give the same probability as the training code
    sample = te.sample(8, random_state=0)
    worst = 0.0
    for p in sample["path"]:
        x = C.preprocess(C.load_gray(p))
        with torch.no_grad():
            z = model(torch.from_numpy(x)[None].to(dev)).item()
        p_train = float(U.apply_cal(z, cal["a"], cal["b"]))
        p_serv = eng.analyze(C.load_gray(p)).p
        worst = max(worst, abs(p_train - p_serv))
    print(f"[parity] max |p_training - p_service| over 8 images = {worst:.2e}  {'OK' if worst < 1e-3 else 'MISMATCH!'}")

    # (b) border-masking ablation
    abl = {}
    for frac in (0.0, 0.08, 0.12, 0.18):
        abl[f"{frac:.2f}"] = float(U.roc_auc_score(y, masked_logits(model, te, frac, dev)))
        print(f"[ablation] mask {frac:.2f}  test AUC = {abl[f'{frac:.2f}']:.3f}")
    (run / "metrics_ablation.json").write_text(json.dumps({"border_mask_test_AUC": abl}, indent=2))

    # (c) Grad-CAM review: half errors, half random correct cases
    pred = pd.read_csv(run / "test_predictions.csv")
    pred["wrong"] = ((pred["zc"] >= np.log(cal["threshold_cal"] / (1 - cal["threshold_cal"]))).astype(int)
                     != (pred["label"] == "PNEUMONIA").astype(int))
    half = a.n_review // 2
    err, ok = pred[pred.wrong], pred[~pred.wrong]
    pick = pd.concat([err.sample(min(half, len(err)), random_state=0), ok.sample(a.n_review - min(half, len(err)), random_state=0)])
    path_of = dict(zip(te["name"], te["path"]))

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = 5; rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.9 * rows))
    table = []
    for ax, (_, r) in zip(np.ravel(axes), pick.iterrows()):
        res = eng.analyze(C.load_gray(path_of[r["name"]]))
        if res.overlay is not None:
            ax.imshow(res.overlay)
        ax.axis("off")
        ax.set_title(f"{'ERR ' if r['wrong'] else ''}true={r['label'][:4]} p={res.p:.2f}\nborder={res.border_mass if res.border_mass is not None else float('nan'):.2f}", fontsize=8)
        table.append({"name": r["name"], "true": r["label"], "wrong": bool(r["wrong"]), "p": res.p,
                      "decision": res.label, "border_mass": res.border_mass, "ood_score": res.ood_score})
    for ax in np.ravel(axes)[len(pick):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(run / "gradcam_review.png", dpi=110)
    t = pd.DataFrame(table); t.to_csv(run / "review_table.csv", index=False)
    print("[gradcam] share of images with >50% of the heat on the border:")
    print(t.assign(border_heavy=t["border_mass"] > 0.5).groupby("wrong")["border_heavy"].agg(["mean", "count"]))
    print(f"\nNow OPEN {run}/gradcam_review.png and write down for each image: lungs / frame+corner / other.")


if __name__ == "__main__":
    main()
