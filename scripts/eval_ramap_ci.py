"""95% confidence intervals for Table IV (synthesized RA maps).

Reports, for every row of Table IV, the four quantities the table reports
(H(W), Pr{W=V}, I_VLB, I_VUB), each with a 95% confidence interval, plus the
split sizes behind them and the largest half-width over all rows.

The interval for each quantity follows from how that estimator is built; see
`intervals`. The model is fixed and the test split is passed through it once, so
these cover test-set sampling only, not training variability.

Usage: python scripts/eval_ramap_ci.py [--wdim 16] [--data-dir <dir>]
"""

import argparse
import os
import sys

import autoroot  # noqa: F401
import numpy as np
import torch
from scipy import stats
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_ramap import (  # noqa: E402
    DEFAULT_LOG_DIR,
    DEVICE,
    RAMAP_CORR_EVE_CONFIGS,
    get_ramap_ckpt,
    load_ramap_datamodule,
    load_ramap_model,
)

CASES = [
    ("No Eve", "no_eve", None),
    ("Uncorrelated Eve", "uncorr_eve", None),
] + [(f"Correlated Eve ({c['range']}, {c['angle']})", "corr_eve", c) for c in RAMAP_CORR_EVE_CONFIGS]
NATS_TO_BITS = 1.0 / np.log(2.0)


def collect(model, dm):
    """Per-sample encoder outputs over the test split."""
    dm.setup()
    pa, pb, le = [], [], []
    with torch.no_grad():
        for batch in dm.test_dataloader():
            batch = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in batch.items()}
            out = model(batch)
            pa.append(out["p_alice"].cpu().numpy())
            pb.append(out["p_bob"].cpu().numpy())
            le.append(model.encoder_eve(batch["xe"]).flatten(0, -2).cpu().numpy())
    return np.concatenate(pa), np.concatenate(pb), np.concatenate(le)


def metrics(pa, pb, le):
    """The four reported quantities, in bits.

    Writing `u_i = p_theta(.|x_i)` and `v_i = log p_psi(.|z_i)`, the leakage
    bounds of Section III-B are

        I_VLB = (1/N) sum_i <u_i, v_i>,
        I_VUB = I_VLB - (1/N^2) sum_ij <u_i, v_j> = I_VLB - <u_bar, v_bar>,

    both evaluated over the whole test split. Training computes the pair matrix
    within a minibatch for cost; over the split there is no such constraint.
    """
    Pab = np.einsum("nw,nv->wv", pa, pb) / len(pa)
    Pab = np.clip(Pab, np.finfo(Pab.dtype).eps, None)
    Pab = Pab / Pab.sum()
    Ha = -(Pab * np.log(Pab.sum(1, keepdims=True))).sum() * NATS_TO_BITS
    acc = float((pa * pb).sum(1).mean())

    u = pa.astype(np.float64)
    v = (le - torch.logsumexp(torch.as_tensor(le), dim=-1, keepdim=True).numpy()).astype(
        np.float64
    )
    a = (u * v).sum(1)
    vlb = float(a.mean()) * NATS_TO_BITS
    vub = float(a.mean() - u.mean(0) @ v.mean(0)) * NATS_TO_BITS
    return dict(Ha=float(Ha), acc=acc, vlb=vlb, vub=vub, u=u, v=v, a=a)


def intervals(pa, pb, point):
    """95% intervals, returned as half-widths. Every quantity here is a smooth
    function of sample means, so all four follow from the delta method (van der
    Vaart, *Asymptotic Statistics*, Cambridge Univ. Press, 1998, Ch. 3): if
    `T = g(Z_bar)` for i.i.d. `Z_i` with covariance `S`, then
    `sqrt(N)(T - g(EZ))` is asymptotically normal with variance
    `grad g' S grad g`, estimated by the sample variance of the influence values
    `h_i = grad g . Z_i`.

    Two of the four reduce to plain means, where the delta method is the t
    interval and nothing more:

      Pr{W=V} = mean_i <u_i, w_i>,   I_VLB = mean_i <u_i, v_i>.

    The other two do not:

      H(W) = -sum_w u_bar_w log u_bar_w,  grad_w = -(ln u_bar_w + 1);
      I_VUB = mean_i <u_i, v_i> - <u_bar, v_bar>,
              h_i = a_i - <v_bar, u_i> - <u_bar, v_i>.

    For H(W) this also avoids the downward bias of resampling the plug-in
    entropy (Paninski, *Neural Computation* 15(6), 2003), which puts a bootstrap
    percentile interval below the estimate. The upper end of the H(W) interval
    is truncated at log2|W|, which the estimand cannot exceed.
    """
    n = len(pa)
    z = stats.norm.ppf(0.975)
    u, v, a = point["u"], point["v"], point["a"]
    half = {}

    half["acc"] = _half_width((pa * pb).sum(1), n, z)
    half["vlb"] = _half_width(a * NATS_TO_BITS, n, z)
    half["vub"] = _half_width((a - v @ u.mean(0) - u @ v.mean(0)) * NATS_TO_BITS, n, z)

    u_bar = u.mean(0)
    g = -(np.log(np.clip(u_bar, np.finfo(u.dtype).eps, None)) + 1.0)
    half["Ha"] = z * np.sqrt(max(float(g @ np.cov(u, rowvar=False) @ g), 0.0) / n) * NATS_TO_BITS
    return half


def _half_width(influence, n, z):
    return z * influence.std(ddof=1) / np.sqrt(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wdim", type=int, default=16)
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    ap.add_argument(
        "--data-dir",
        default=None,
        help="RA-map data directory; replaces the one stored in the checkpoint",
    )
    args = ap.parse_args()

    log_dir = os.path.abspath(args.log_dir)
    rows, split, widest = [], None, 0.0

    for case, scenario, cfg in CASES:
        ckpt = get_ramap_ckpt(log_dir, scenario, args.wdim, eve_config=cfg)
        if not os.path.exists(ckpt):
            print(f"[skip] {case}: no checkpoint", flush=True)
            continue
        dm = load_ramap_datamodule(ckpt, args.data_dir)
        model = load_ramap_model(ckpt).eval()
        pa, pb, le = collect(model, dm)
        point = metrics(pa, pb, le)
        half = intervals(pa, pb, point)
        if split is None:
            split = [len(dm.data_train), len(dm.data_val), len(dm.data_test)]

        def fmt(key, upper=np.inf):
            lo, hi = point[key] - half[key], min(point[key] + half[key], upper)
            return f"{point[key]:.3f} [{lo:.3f}, {hi:.3f}]"

        keys = ["Ha", "acc"] if scenario == "no_eve" else ["Ha", "acc", "vlb", "vub"]
        widest = max(widest, *(half[k] for k in keys))
        rows.append(
            [
                case,
                fmt("Ha", upper=np.log2(pa.shape[1])),
                fmt("acc"),
                "-" if scenario == "no_eve" else fmt("vlb"),
                "-" if scenario == "no_eve" else fmt("vub"),
            ]
        )
        print(f"  {case} done", flush=True)
        del model
        torch.cuda.empty_cache()

    if split is not None:
        print(f"\nsplit: train {split[0]}, validation {split[1]}, test {split[2]}")
    print("\n=== Table IV with 95% confidence intervals ===")
    print(
        tabulate(
            rows,
            headers=["case", "H(W) [bits]", "Pr{W=V}", "I_VLB", "I_VUB"],
            tablefmt="github",
        )
    )
    print(f"\nlargest half-width over all rows and quantities: {widest:.4f}")

    out = os.path.join(os.path.dirname(__file__), "..", "results", "data", "ramap_ci.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, rows=np.asarray(rows, dtype=object), split=split, widest=widest)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
