"""
Stages 4-5: per-sample fits across every wear class, then the paper's result
figures.

    python run_experiment.py --dir dataset --n 50

Reproduces:
  Table 3   max / min / mean / variance of identified gaps per class
  Fig. 13   Delta convergence trace vs callback step
  Fig. 14   polar nonagon of the 9 gaps, one curve per class
  Fig. 16   scatter of identified gap vs sample index, all classes
  Fig. 19   volumetric efficiency per sample
"""
import argparse
import json
import numpy as np

from config import CFG
from data import build_samples, WEAR_FILES
from train import fit_many


def summarise(res):
    """Paper Table 3."""
    g = np.concatenate([r["delta2_um"] for r in res])
    return dict(maximum=float(g.max()), minimum=float(g.min()),
                mean=float(g.mean()), variance=float(g.var()),
                n_fits=len(res), converged=int(sum(r["converged"] for r in res)),
                eta_v_mean=float(np.mean([r["eta_v"] for r in res])))


def plot_all(all_res, out="figures"):
    import os
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    classes = sorted(all_res)
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(classes)))

    # Fig. 13 - convergence traces (first sample of each class)
    fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 3.2),
                             squeeze=False)
    for ax, w in zip(axes[0], classes):
        tr = all_res[w][0]["trace"]
        for i in range(tr.shape[1]):
            ax.plot(tr[:, i], lw=1, label=f"P{i+1}")
        ax.set_title(f"{w} um"); ax.set_xlabel("callback step")
        ax.set_ylabel("piston gap / um"); ax.grid(alpha=.3)
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(f"{out}/fig13_convergence.png", dpi=150)

    # Fig. 14 - polar
    fig = plt.figure(figsize=(5.5, 5.5))
    ax = fig.add_subplot(111, projection="polar")
    ang = np.linspace(0, 2 * np.pi, CFG.Z, endpoint=False)
    for c, w in zip(colors, classes):
        g = np.median([r["delta2_um"] for r in all_res[w]], axis=0)
        g = np.roll(g, -g.argmax() + CFG.Z - 1)      # align max to P9, as the paper does
        ax.plot(np.r_[ang, ang[:1]], np.r_[g, g[:1]], color=c, label=f"{w} um")
    ax.set_xticks(ang); ax.set_xticklabels([f"P{i+1}" for i in range(CFG.Z)])
    ax.legend(bbox_to_anchor=(1.25, 1.05), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/fig14_polar.png", dpi=150)

    # Fig. 16 + Fig. 19
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7))
    off = 0
    for c, w in zip(colors, classes):
        R = all_res[w]
        x = np.arange(off, off + len(R))
        a1.scatter(np.repeat(x, CFG.Z), np.concatenate([r["delta2_um"] for r in R]),
                   s=9, color=c, label=f"{w} um")
        a2.scatter(x, [r["eta_v"] for r in R], s=14, color=c, label=f"{w} um")
        off += len(R)
    a1.set_ylabel("identified piston gap / um"); a1.grid(alpha=.3); a1.legend(fontsize=8)
    a2.set_xlabel("sample"); a2.set_ylabel("volumetric efficiency / %")
    a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f"{out}/fig16_19_scatter.png", dpi=150)
    print(f"figures -> {out}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="dataset")
    ap.add_argument("--n", type=int, default=50, help="samples per class (paper: 50)")
    ap.add_argument("--wear", type=int, nargs="*", default=sorted(WEAR_FILES))
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--epochs", type=int, help="override train_epochs (paper: 50000)")
    ap.add_argument("--pretrain", type=int, help="override pretrain_epochs (paper: 10000)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel fits; try 6 on an 8-core M1")
    args = ap.parse_args()

    cfg = CFG
    if args.epochs:
        cfg.train_epochs = args.epochs
    if args.pretrain:
        cfg.pretrain_epochs = args.pretrain
    if cfg.train_epochs < 50_000:
        print(f"[!] train_epochs={cfg.train_epochs} (paper: 50000). Fine for a "
              f"shakedown; Delta will NOT have converged. Do not read results "
              f"off a short run.\n")
    print(f"fs={cfg.fs:g} Hz | {cfg.samples_per_rev:.1f} samples/rev | "
          f"feature dim {cfg.feature_dim} | lambda_phys {cfg.lambda_phys}")
    print("Gate: `python simulate.py identify` must pass before any of this "
          "means anything.\n")

    all_res, table = {}, {}
    for w in args.wear:
        print(f"\n===== wear {w} um =====")
        samples = build_samples(w, args.dir, cfg, n_samples=args.n)
        print(f"{len(samples)} one-revolution samples of "
              f"{len(samples[0][0])} points each")
        res = fit_many(samples, cfg, jobs=args.jobs)
        all_res[w] = res
        table[w] = summarise(res)
        print(f"  -> {table[w]}")

    print("\n===== Table 3 =====")
    print(f"{'wear':>6} {'max':>8} {'min':>8} {'mean':>8} {'var':>10} "
          f"{'eta_v':>8} {'conv':>6}")
    for w, s in table.items():
        print(f"{w:>6} {s['maximum']:8.2f} {s['minimum']:8.2f} {s['mean']:8.2f} "
              f"{s['variance']:10.2f} {s['eta_v_mean']:8.2f} "
              f"{s['converged']}/{s['n_fits']}")

    with open(args.out, "w") as f:
        json.dump({str(w): dict(summary=table[w],
                                gaps=[r["delta2_um"].tolist() for r in all_res[w]],
                                eta_v=[r["eta_v"] for r in all_res[w]])
                   for w in all_res}, f, indent=2)
    print(f"\nresults -> {args.out}")

    try:
        plot_all(all_res)
    except ImportError:
        print("matplotlib missing - skipping figures")

    print("""
ACCEPTANCE CRITERIA (paper Sec. 4.3, 5.1):
  1. Healthy class is the control: all 9 gaps near-equal, small variance.
     One outlier piston in healthy means the fit is chasing noise and
     nothing downstream is trustworthy.
  2. Wear classes: ONE gap separates from the other eight, at the SAME
     piston index across samples. Position stability matters more than
     absolute value.
  3. Monotonicity: max gap rises with the wear label. This is the actual
     replication claim.
  4. Offset: the paper found identified ~= baseline clearance + implanted
     wear (14 um healthy, then 28/59/92 for 19/39/77 um). Identified values
     landing ~15 um above the labels is the expected pattern.""")


if __name__ == "__main__":
    main()
