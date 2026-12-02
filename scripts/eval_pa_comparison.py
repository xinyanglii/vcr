"""Final key rate — VPQ (no PA) vs baselines (with PA).

Same data, same alphabet, same RS reconciliation for every method. The only
difference is the extra privacy-amplification step the baselines need to bring
their leakage down to what VPQ already reaches; its cost is the
leftover-hash-lemma accounting.

The RS sweep is run once per method and the whole rate-KMR curve is kept, so the
operating point can be re-selected at several KMR ceilings without re-decoding.
Blocks that fail reconciliation are dropped after key verification, hence the
`delivered = (1 - KMR) x final` column — the comparable one when the methods sit
at different KMRs.

Usage: python scripts/eval_pa_comparison.py [--snr 20] [--scenario corr_eve]
                                            [--max-kmr 0.1 0.2 0.3]
"""

import argparse
import os
import sys

import autoroot  # noqa: F401
import numpy as np
import torch
from scipy.stats import norm
from tabulate import tabulate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_fading import (  # noqa: E402
    CHANNEL_DIM,
    WDIMS,
    eval_conv_kg,
    eval_feature_baseline,
    eval_vpq,
    get_baseline_ckpt,
    get_vpq_ckpt,
    make_eve_estimator,
)

from src.models.daae_module import DAAELitModule  # noqa: E402
from src.models.key_reconcile import key_reconcile_sweep  # noqa: E402
from src.models.miae_module import MIAELitModule  # noqa: E402
from src.models.vpq_module import (  # noqa: E402
    VariationalProbabilisticQuantizationLitModule as VPQ,
)
from src.utils.metrics import conditional_entropy_stats, estimate_mi_wz  # noqa: E402

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EPS = 1e-9  # leftover-hash-lemma smoothing and hashing security parameter
BLOCK_LENGTHS = [1e3, 1e4, 1e5, 1e6]


def pa_final_rate(reconciled_rate, i_wz, var_wz, n, target_leak):
    """Rate after privacy amplification down to `target_leak` bits/symbol.

    Removes the excess leakage and charges the finite-length costs of the
    leftover hash lemma: the smooth min-entropy gap sqrt(n*V)*Phi^{-1}(1-eps)
    and the 2*log2(1/eps) hashing term, amortized over the block.
    """
    excess = max(0.0, i_wz - target_leak)
    penalty = (np.sqrt(n * max(var_wz, 0.0)) * norm.ppf(1 - EPS) + 2 * np.log2(1 / EPS)) / n
    return max(0.0, reconciled_rate - excess - penalty)


def pa_deficit(var_wz, n):
    """Delta(N) = sqrt(V/N) Phi^{-1}(1 - eps) + 2 log2(1/eps) / N, eq. (33)."""
    return np.sqrt(max(var_wz, 0.0) / n) * norm.ppf(1 - EPS) + 2 * np.log2(1 / EPS) / n


def equal_gap_block_length(var_wz, gap, lo=10.0, hi=1e6):
    """Block length in [lo, hi] at which Delta(N) = gap, or None if outside."""
    if not pa_deficit(var_wz, hi) <= gap <= pa_deficit(var_wz, lo):
        return None
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if pa_deficit(var_wz, mid) > gap:
            lo = mid
        else:
            hi = mid
    return np.sqrt(lo * hi)


def pick(curve, max_kmr):
    """Highest-rate point on the RS sweep whose block error rate clears max_kmr."""
    ok = [(kr, b) for _, kr, b in curve if b < max_kmr]
    return max(ok, default=(0.0, 1.0))


def measure(name, res):
    """Full RS rate-KMR sweep, measured leakage, and its variance."""
    mi, logp, _ = estimate_mi_wz(
        res["ze"],
        res["w"],
        res["q"],
        make_eve_estimator(CHANNEL_DIM, res["q"]),
        DEVICE,
        return_logp=True,
    )
    _, var = conditional_entropy_stats(logp)
    rs = key_reconcile_sweep(res["w"], res["v"], res["q"])
    return {
        "name": name,
        "q": res["q"],
        "curve": rs["curve"],
        "I_WZ": mi,
        "V": var,
        "n": res["q"] - 1,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snr", type=float, default=20.0)
    ap.add_argument("--scenario", default="corr_eve", choices=["uncorr_eve", "corr_eve"])
    ap.add_argument("--max-batches", type=int, default=500)
    ap.add_argument(
        "--max-kmr",
        type=float,
        nargs="+",
        default=[0.1, 0.2, 0.3],
        help="KMR ceilings to tabulate; the sweep is run once and re-selected per ceiling",
    )
    ap.add_argument("--log-dir", default=os.path.join(os.path.dirname(__file__), "..", "logs"))
    args = ap.parse_args()

    corr = args.scenario == "corr_eve"
    log_dir = os.path.abspath(args.log_dir)
    rows = []

    print(f"SNR={args.snr} dB, scenario={args.scenario}", flush=True)
    for wdim in WDIMS:
        ck = get_vpq_ckpt(log_dir, "corr_eve" if corr else "uncorr_eve", wdim)
        if not ck or not os.path.exists(ck):
            continue
        model = VPQ.load_from_checkpoint(ck, map_location=DEVICE).to(DEVICE).eval()
        rows.append(
            measure(
                f"VPQ W={wdim}", eval_vpq(model, args.snr, 0.0, corr, args.max_batches, DEVICE)
            )
        )
        print(f"  VPQ W={wdim} done", flush=True)
        del model
        torch.cuda.empty_cache()

    rows.append(measure("Conv. KG", eval_conv_kg(args.snr, 0.0, corr, args.max_batches)))
    print("  Conv. KG done", flush=True)

    for label, cls, tag in [("MIAE", MIAELitModule, "miae"), ("DAAE", DAAELitModule, "daae")]:
        ck = get_baseline_ckpt(log_dir, tag)
        if not ck:
            print(f"  [skip] {label}: no checkpoint", flush=True)
            continue
        model = cls.load_from_checkpoint(ck, map_location=DEVICE).to(DEVICE).eval()
        rows.append(
            measure(
                label, eval_feature_baseline(model, args.snr, 0.0, corr, args.max_batches, DEVICE)
            )
        )
        print(f"  {label} done", flush=True)
        del model
        torch.cuda.empty_cache()

    # Target: the leakage VPQ already achieves at the baselines' alphabet (q=256).
    ref = [r for r in rows if r["name"] == "VPQ W=256"]
    target = ref[0]["I_WZ"] if ref else min(r["I_WZ"] for r in rows if r["name"].startswith("VPQ"))

    for max_kmr in args.max_kmr:
        table = []
        for r in rows:
            rate, kmr = pick(r["curve"], max_kmr)
            needs_pa = r["I_WZ"] > target + 1e-12
            final = pa_final_rate(rate, r["I_WZ"], r["V"], r["n"], target) if needs_pa else rate
            table.append(
                [
                    r["name"],
                    r["q"],
                    f"{rate:.3f}",
                    f"{kmr:.3f}",
                    f"{r['I_WZ']:.3f}",
                    "yes" if needs_pa else "no",
                    f"{final:.3f}",
                    f"{(1 - kmr) * final:.3f}",
                ]
            )
        print(
            f"\n=== KMR ceiling {max_kmr}; leakage budget {target:.3f} bit/symbol "
            f"(the level VPQ reaches without PA) ==="
        )
        print(
            tabulate(
                table,
                headers=[
                    "method",
                    "q",
                    "after RS",
                    "KMR",
                    "I(W;Z)",
                    "PA?",
                    "final",
                    "delivered",
                ],
                tablefmt="github",
            )
        )
    print(
        "\n'delivered' = (1 - KMR) x final: blocks that fail reconciliation are dropped\n"
        "after key verification, so it is the comparable column when KMRs differ."
    )

    out = os.path.join(os.path.dirname(__file__), "..", "results", "data", "pa_comparison.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, rows=np.asarray(rows, dtype=object), snr=args.snr, scenario=args.scenario)
    print(f"\nsaved -> {out}")

    print(f"\n=== Privacy-amplification deficit Delta(N), eps={EPS:g} (bit/symbol) ===")
    print(
        tabulate(
            [
                [r["name"], f"{r['V']:.3f}"] + [f"{pa_deficit(r['V'], n):.4f}" for n in BLOCK_LENGTHS]
                for r in rows
            ],
            headers=["method", "V"] + [f"N={n:g}" for n in BLOCK_LENGTHS],
            tablefmt="github",
        )
    )

    sweep_path = os.path.join(
        os.path.dirname(__file__), "..", "results", "data", "fading_snr_sweep_corr_eve.npz"
    )
    if os.path.exists(sweep_path):
        sweep = np.load(sweep_path, allow_pickle=True)["data"].item()
        csk_conv = sweep["Conv. KG (b=1)"][args.snr]["C_SK"]
        csk_vpq = sweep["VPQ W=256"][args.snr]["C_SK"]
        gap = csk_conv - csk_vpq
        conv = [r for r in rows if r["name"] == "Conv. KG"][0]
        n_eq = equal_gap_block_length(conv["V"], gap)
        print(
            f"\nC_SK(Conv. KG) - C_SK(VPQ W=256) = {gap:.4f} bit/symbol at {args.snr:g} dB; "
            + (
                f"Delta(N) of Conv. KG equals it at N = {n_eq:.0f}"
                if n_eq is not None
                else "Delta(N) of Conv. KG does not reach it for N in [10, 1e6]"
            )
        )


if __name__ == "__main__":
    main()
