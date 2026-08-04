"""Train the v1 grasp-feasibility MLP on perception features (visible objects only,
standardized inputs) from the synthetic dataset.
    python scripts/train_grasp.py --epochs 120
    python scripts/train_grasp.py --smoke
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inmoov_grasp.grasp.feasibility_net import GraspFeasibilityMLP  # noqa: E402


def load_xy(d):
    files = sorted(glob.glob(str(Path(d) / "*.npz")))
    F, y = [], []
    for fn in files:
        z = np.load(fn)
        if not bool(z["visible"]):
            continue                      # can't grasp what the camera can't see
        F.append(z["f"])
        y.append(float(z["success"]))
    return np.array(F, dtype="float32"), np.array(y, dtype="float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default="checkpoints/feasibility_mlp.pt")
    ap.add_argument("--balance", action="store_true",
                    help="class-balance the loss (pos_weight) for sparse-positive data")
    a = ap.parse_args()

    F, y = load_xy(a.data)
    if len(F) < 8:
        raise SystemExit(f"need >=8 visible samples, got {len(F)} -- run scripts/gen_data.py first")
    n = len(F)
    idx = np.random.default_rng(0).permutation(n)
    ntr = int(0.8 * n)
    tr, va = idx[:ntr], idx[ntr:]

    mu = F[tr].mean(0)
    sd = F[tr].std(0) + 1e-6
    Fn = (F - mu) / sd                    # standardize on train stats

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Ft = torch.tensor(Fn).to(dev)
    yt = torch.tensor(y).to(dev)

    net = GraspFeasibilityMLP(in_dim=F.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), a.lr)
    if a.balance:                                   # upweight the rare positive class
        npos = float(y[tr].sum()); nneg = float(len(tr) - npos)
        pw = torch.tensor(nneg / max(npos, 1.0)).to(dev)
        lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        print(f"class-balanced: pos_weight={float(pw):.2f}")
    else:
        lossf = nn.BCEWithLogitsLoss()
    epochs = 1 if a.smoke else a.epochs
    best = 0.0
    for ep in range(epochs):
        net.train()
        perm = np.random.default_rng(ep).permutation(tr)
        last = 0.0
        for i in range(0, len(perm), a.bs):
            b = perm[i:i + a.bs]
            opt.zero_grad(); loss = lossf(net(Ft[b]), yt[b]); loss.backward(); opt.step()
            last = float(loss.item())
        net.eval()
        with torch.no_grad():
            pv = (torch.sigmoid(net(Ft[va])) > 0.5).float()
            acc = (pv == yt[va]).float().mean().item() if len(va) else float("nan")
        best = max(best, acc)
        if (ep + 1) % 20 == 0 or ep == 0:
            print(f"epoch {ep+1}/{epochs} loss={last:.3f} val_acc={acc:.2f}")

    # final-epoch val confusion -> precision/recall (acc alone hides class collapse)
    net.eval()
    with torch.no_grad():
        pv = (torch.sigmoid(net(Ft[va])) > 0.5).float()
        yv = yt[va]
        tp = float(((pv == 1) & (yv == 1)).sum()); fp = float(((pv == 1) & (yv == 0)).sum())
        fn = float(((pv == 0) & (yv == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    # calibrate the decision threshold on the val split: sweep 0.25..0.75 and
    # keep whichever maximizes balanced accuracy (robust to class imbalance,
    # unlike raw accuracy which a majority-class collapse can inflate).
    with torch.no_grad():
        pv_prob = torch.sigmoid(net(Ft[va])).cpu().numpy()
    yv_np = yt[va].cpu().numpy()
    best_t, best_ba = 0.5, -1.0
    t = 0.25
    while t <= 0.75 + 1e-9:
        pred = (pv_prob >= t).astype("float32")
        tp_ = float(((pred == 1) & (yv_np == 1)).sum())
        tn_ = float(((pred == 0) & (yv_np == 0)).sum())
        fn_ = float(((pred == 0) & (yv_np == 1)).sum())
        fp_ = float(((pred == 1) & (yv_np == 0)).sum())
        tpr = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        tnr = tn_ / (tn_ + fp_) if (tn_ + fp_) else 0.0
        ba = 0.5 * (tpr + tnr)
        if ba > best_ba:
            best_ba, best_t = ba, round(t, 3)
        t += 0.025

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "thresh": best_t}, a.out)
    print(f"device={dev} visible_n={n} train={len(tr)} val={len(va)} pos={int(y.sum())} "
          f"best_val_acc={best:.2f} val_precision={prec:.2f} val_recall={rec:.2f} val_f1={f1:.2f}")
    print(f"calibrated thresh={best_t:.3f} val_balanced_acc={best_ba:.4f}")
    print(f"saved -> {a.out}")
    print("TRAIN_OK")


if __name__ == "__main__":
    main()
