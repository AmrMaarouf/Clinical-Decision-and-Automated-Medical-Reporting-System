"""Step 2: fine-tune in two stages (guide: freeze -> unfreeze the last block with a 10x smaller lr).

    python -m ml.train --data data --out runs/xray_v1
Needs a GPU for a sane speed (use Colab if your laptop has none).
"""
import argparse
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score

from ml import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--root")
    ap.add_argument("--out", default="runs/xray_v1")
    ap.add_argument("--epochs1", type=int, default=3); ap.add_argument("--epochs2", type=int, default=6)
    ap.add_argument("--lr1", type=float, default=1e-3); ap.add_argument("--lr2", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=C.SEED)
    a = ap.parse_args()

    C.seed_everything(a.seed)
    dev = C.get_device()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sp = C.load_data(a.data, a.root)
    tr_df, va_df = sp["train"], sp["val"]
    tr_dl, va_dl = C.make_loader(tr_df, True, a.batch, a.seed), C.make_loader(va_df, False, 64, a.seed)
    y_val = va_df["y"].values

    model = C.build_ft(dev)
    n_pos = int(tr_df["y"].sum()); n_neg = len(tr_df) - n_pos
    pos_weight = n_neg / n_pos
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
    print(f"device={dev}  train={len(tr_df)} (pos={n_pos}, neg={n_neg})  pos_weight={pos_weight:.3f}")
    log = []

    def run_stage(tag, epochs, lr):
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        best, bad, ckpt = -1.0, 0, out / f"ckpt_{tag}.pt"
        for ep in range(1, epochs + 1):
            model.eval()                                       # frozen BatchNorm everywhere ...
            if tag == "stage2":                                # ... except the block we train
                model.backbone.features.denseblock4.train(); model.backbone.features.norm5.train()
            tot = 0.0
            for x, y in tr_dl:
                x, y = x.to(dev), y.to(dev)
                loss = lossf(model(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(y)
            auc = float(roc_auc_score(y_val, C.get_logits(model, va_dl, dev)))
            log.append({"stage": tag, "epoch": ep, "train_loss": tot / len(tr_df), "val_AUC": auc})
            print(f"{tag} ep{ep}: train_loss={tot/len(tr_df):.4f}  val_AUC={auc:.4f}")
            if auc > best:
                best, bad = auc, 0; torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
                if bad >= a.patience:
                    print("early stop"); break
        model.load_state_dict(torch.load(ckpt, map_location=dev))     # back to the best epoch
        return best

    t0 = time.time()
    for p in model.backbone.parameters(): p.requires_grad = False
    for p in model.head.parameters(): p.requires_grad = True
    b1 = run_stage("stage1", a.epochs1, a.lr1)
    for p in model.backbone.features.denseblock4.parameters(): p.requires_grad = True
    for p in model.backbone.features.norm5.parameters(): p.requires_grad = True
    b2 = run_stage("stage2", a.epochs2, a.lr2)

    (out / "train_log.json").write_text(json.dumps(log, indent=1))
    (out / "run_info.json").write_text(json.dumps({
        "args": vars(a), "device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "torch": torch.__version__, "torchxrayvision": xrv.__version__, "python": platform.python_version(),
        "weights": C.WEIGHTS, "n_train": len(tr_df), "pos_weight": pos_weight,
        "best_val_AUC_stage1": b1, "best_val_AUC_stage2": b2, "minutes": round((time.time() - t0) / 60, 1)}, indent=1))
    print(f"done. best val AUC stage2 = {b2:.4f}  ->  {out}/ckpt_stage2.pt")


if __name__ == "__main__":
    main()
