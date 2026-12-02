"""Post-hoc quantizer ablation on the frozen MIAE and DAAE encoders (Table I).

The reference learning-based methods optimize on continuous features and
quantize afterwards. This script holds the trained encoder fixed and varies only
that last step, so the effect of the quantizer is separated from the effect of
the representation:

  cdf-1   per-dimension CDF quantization at 1 bit (q=256)
  kmeans  vector quantization over the 8 dimensions jointly, at q=256
  guard   CDF at 1 bit with a guard band of 20% / 40% around each threshold,
          the standard remedy for mismatch in this literature

`cdf-1` places its cells one dimension at a time; `kmeans` uses the same
alphabet but places its cells with the joint structure across dimensions;
`guard` keeps `cdf-1` and discards the samples that fall near a boundary, which
is where disagreement comes from. Every variant is scored the same way: I(W;V)
from the joint histogram, and I(W;Z) from a predictor trained from scratch on
Eve's observation, as for every method in the comparison table.

Usage: python scripts/eval_quantizer_ablation.py [--snr 20] [--max-batches 500]
"""

import argparse
import os
import sys

import autoroot  # noqa: F401
import numpy as np
import torch
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_fading import (  # noqa: E402
    CHANNEL_DIM,
    get_baseline_ckpt,
    make_datamodule,
    make_eve_estimator,
)

from src.models.daae_module import DAAELitModule  # noqa: E402
from src.models.miae_module import MIAELitModule  # noqa: E402
from src.utils.metrics import compute_mi_from_joint, estimate_mi_wz  # noqa: E402
from src.utils.quantize import (  # noqa: E402
    extract_features,
    features_to_composite_symbols,
)


def kmeans_symbols(za, zb, q, device, iters=50, seed=0):
    """Vector-quantize both feature streams against one codebook.

    Lloyd's algorithm on the GPU, initialized by k-means++. The codebook is
    fitted on Alice's features and applied to Bob's, mirroring what the CDF
    variant does with its thresholds, so the two differ only in whether the
    cells are per-dimension or joint.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.as_tensor(np.asarray(za, np.float32), device=device)
    b = torch.as_tensor(np.asarray(zb, np.float32), device=device)

    # k-means++ seeding
    c = a[torch.randint(len(a), (1,), generator=g).to(device)]
    for _ in range(q - 1):
        d2 = torch.cdist(a, c).pow(2).min(1).values
        idx = torch.multinomial(d2 / d2.sum().clamp_min(1e-30), 1)
        c = torch.cat([c, a[idx]])

    for _ in range(iters):
        assign = torch.cdist(a, c).argmin(1)
        for k in range(q):
            m = assign == k
            if m.any():
                c[k] = a[m].mean(0)
    return (
        torch.cdist(a, c).argmin(1).cpu().numpy(),
        torch.cdist(b, c).argmin(1).cpu().numpy(),
    )


def guard_band_symbols(za, zb, alpha):
    """CDF quantization with a guard band, the standard mismatch remedy.

    Samples whose value falls within a band around a quantizer threshold are the
    ones that disagree, so both parties drop them: Alice marks the indices from
    her own features and announces them, which reveals no value. `alpha` is the
    fraction of each dimension's mass inside the band. A sample survives only if
    it is outside the band in every dimension, so the retained fraction falls
    quickly with the number of dimensions — the rate per observation, not per
    surviving symbol, is what the method costs.

    Returns the surviving symbols and the boolean mask, so that Eve's
    observations are indexed by the same mask rather than by a second copy of
    the thresholding.
    """
    za, zb = np.asarray(za), np.asarray(zb)
    keep = np.ones(len(za), bool)
    bits_a, bits_b = [], []
    for d in range(za.shape[1]):
        lo, mid, hi = np.quantile(za[:, d], [0.5 - alpha / 2, 0.5, 0.5 + alpha / 2])
        keep &= (za[:, d] <= lo) | (za[:, d] >= hi)
        bits_a.append((za[:, d] >= mid).astype(np.int64))
        bits_b.append((zb[:, d] >= mid).astype(np.int64))
    powers = 2 ** np.arange(za.shape[1] - 1, -1, -1)
    w = (np.stack(bits_a, 1) * powers).sum(1)
    v = (np.stack(bits_b, 1) * powers).sum(1)
    return w[keep], v[keep], keep


def score(w, v, q, ze, device):
    """The reported quantities, measured as they are for every other method."""
    m = compute_mi_from_joint(np.asarray(w), np.asarray(v), q)
    i_wz = estimate_mi_wz(ze, np.asarray(w), q, make_eve_estimator(CHANNEL_DIM, q), device)
    return m, i_wz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--max-batches", type=int, default=500)
    ap.add_argument("--log-dir", default=os.path.join(os.path.dirname(__file__), "..", "logs"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log_dir = os.path.abspath(args.log_dir)
    rows = []

    for label, cls, tag in [("MIAE", MIAELitModule, "miae"), ("DAAE", DAAELitModule, "daae")]:
        ck = get_baseline_ckpt(log_dir, tag)
        if not ck:
            print(f"[skip] {label}: no checkpoint", flush=True)
            continue
        model = cls.load_from_checkpoint(ck, map_location=device).to(device).eval()
        dm = make_datamodule(args.snr, 0.0, True)
        dm.setup()
        za, zb, ze = extract_features(
            model, dm.test_dataloader(), device, max_batches=args.max_batches
        )

        w1, v1, q1 = features_to_composite_symbols(za, zb, b=1)
        wk, vk = kmeans_symbols(za, zb, q1, device)
        variants = [
            ("CDF, 1 bit/dim", w1, v1, q1, 1.0, ze),
            ("k-means, joint", wk, vk, q1, 1.0, ze),
        ]
        for alpha in (0.2, 0.4):
            wg, vg, keep = guard_band_symbols(za, zb, alpha)
            variants.append(
                (f"guard band {alpha:.0%}", wg, vg, q1, keep.mean(), np.asarray(ze)[keep])
            )

        for name, w, v, q, kept, ze_v in variants:
            m, i_wz = score(w, v, q, ze_v, device)
            csk = max(0.0, m["I_WV"] - i_wz)
            # Per observation, not per surviving symbol: a guard band buys
            # agreement by discarding samples, and the two must be read together.
            per_obs = csk * kept
            print(
                f"  {label} / {name}: q={q} H(W)={m['H_W']:.3f} I(W;V)={m['I_WV']:.3f} "
                f"p_e={m['p_e']:.4f} I(W;Z)={i_wz:.3f} C_SK={csk:.3f} "
                f"kept={kept:.3f} C_SK/obs={per_obs:.3f}",
                flush=True,
            )
            rows.append(
                [label, name, q, f"{m['H_W']:.3f}", f"{m['I_WV']:.3f}", f"{m['p_e']:.4f}"]
                + [f"{i_wz:.3f}", f"{csk:.3f}", f"{kept:.3f}", f"{per_obs:.3f}"]
            )
        del model
        torch.cuda.empty_cache()

    print(f"\n=== Quantizer ablation, fading, corr Eve, SNR_ab={args.snr:.0f} dB ===")
    print(
        tabulate(
            rows,
            headers=[
                "baseline",
                "quantizer",
                "q",
                "H(W)",
                "I(W;V)",
                "p_e",
                "I(W;Z)",
                "C_SK",
                "kept",
                "C_SK/obs",
            ],
            tablefmt="github",
        )
    )
    out = os.path.join(os.path.dirname(__file__), "..", "results", "data", "quantizer_ablation.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, rows=np.asarray(rows, dtype=object), snr=args.snr)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
