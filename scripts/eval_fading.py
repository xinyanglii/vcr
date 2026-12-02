"""Fading channel evaluation for mixed-SNR trained models.

Mixed-SNR models see SNR_ab ~ Uniform[0, 30] dB during training. This script
generates test data at specific SNR points so we can plot per-SNR metric curves.

Subcommands
-----------
snr  SNR sensitivity sweep across all methods (VPQ W=16..256, Conv. KG, MIAE,
     DAAE). Computes I(W;V), H(W), p_e per SNR point; estimates I(W;Z) and C_SK
     when an Eve is present (auto for uncorr_eve / corr_eve scenarios).

kmr  RS code-offset reconciliation KMR at a fixed test SNR (default 20 dB),
     for VPQ at W=16..256 across all three Eve scenarios.

Outputs are saved to results/data/. Example:
  python scripts/eval_fading.py snr --scenario no_eve
  python scripts/eval_fading.py snr --scenario corr_eve
  python scripts/eval_fading.py kmr
"""

import argparse
import os

import autoroot  # noqa: F401
import lightning as L
import numpy as np
import torch
from tabulate import tabulate
from torch.distributions.categorical import Categorical

# Avoid "Too many open files" when we spawn fresh DataLoader workers for each
# (method, scenario, SNR point). The default "file_descriptor" strategy leaks
# fds across hundreds of iterations; "file_system" uses named tmpfiles instead.
torch.multiprocessing.set_sharing_strategy("file_system")

from src.data.fading_datamodule import FadingDataModule
from src.models.components.encdec import MLPEncDec
from src.models.daae_module import DAAELitModule
from src.models.key_reconcile import key_reconcile, key_reconcile_sweep
from src.models.miae_module import MIAELitModule
from src.models.vpq_module import VariationalProbabilisticQuantizationLitModule as VPQ
from src.utils.ckpt import latest_last_ckpt
from src.utils.metrics import compute_mi_from_joint, estimate_mi_wz
from src.utils.quantize import (
    cdf_quantize,
    extract_features,
    features_to_composite_symbols,
    gray_encode_array,
)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "data")
WDIMS = [16, 32, 64, 128, 256]
CHANNEL_DIM = 8  # d (fading channel dimension, used by all fading experiments)

L.seed_everything(10)


# ================================================================== #
#  Checkpoint path helpers
# ================================================================== #

_CKPT_DIRS = {
    "vpq": {
        "no_eve": "fading_no_eve/D8/W{wdim}",
        "uncorr_eve": "fading_with_eve/D8/correlated_eve=False/W{wdim}",
        "corr_eve": "fading_corr_eve_twostage/ft_W{wdim}",
    },
    "miae": "miae_fading/D8/M8",
    "daae": "daae_fading/D8",
}


def _find_ckpt(log_dir, subdir):
    """Latest `last*.ckpt` under `<log_dir>/<subdir>/checkpoints/`, or None.

    None means the run has not been trained yet; callers print a skip line.
    """
    try:
        return latest_last_ckpt(os.path.join(log_dir, subdir, "checkpoints"))
    except FileNotFoundError:
        return None


def get_vpq_ckpt(log_dir, scenario, wdim):
    """Path to the latest VPQ `last*.ckpt` for a given scenario and wdim."""
    return _find_ckpt(log_dir, _CKPT_DIRS["vpq"][scenario].format(wdim=wdim))


def get_baseline_ckpt(log_dir, method):
    """Path to the latest baseline `last*.ckpt` for miae/daae."""
    return _find_ckpt(log_dir, _CKPT_DIRS[method])


# ================================================================== #
#  Data helpers
# ================================================================== #


def make_datamodule(snr_ab, snr_eve=0.0, corr_eve=False):
    """FadingDataModule at a specific SNR point (channel_db=0, noise_db = -SNR)."""
    return FadingDataModule(
        channel_dim=CHANNEL_DIM,
        noise_db_alice=-snr_ab,
        noise_db_bob=-snr_ab,
        noise_db_eve=-snr_eve,
        correlated_eve=corr_eve,
        batch_size=2048,
        num_workers=1,
    )


def collect_raw_data(dm, max_batches):
    """Collect (xa, xb, xe) numpy arrays from datamodule's test dataloader."""
    dm.setup()
    xa, xb, xe = [], [], []
    for i, batch in enumerate(dm.test_dataloader()):
        if i >= max_batches:
            break
        xa.append(batch["xa"].numpy())
        xb.append(batch["xb"].numpy())
        xe.append(batch["xe"].numpy())
    return np.concatenate(xa), np.concatenate(xb), np.concatenate(xe)


# ================================================================== #
#  Per-method evaluation at a single SNR point
#  Each returns: {w, ze, q, I_WV, H_W, uniformity, p_e, R_univ}
# ================================================================== #


def eval_conv_kg(snr_ab, snr_eve, corr_eve, max_batches, ql=1, alpha=0.0):
    """Conv. KG (Zhang2016): per-dim CDF quantize -> Gray code -> composite symbol."""
    dm = make_datamodule(snr_ab, snr_eve, corr_eve)
    xa, xb, xe = collect_raw_data(dm, max_batches)
    d = xa.shape[1]
    total_bits = d * ql
    q = 2**total_bits

    bits_a_list, bits_b_list, valid_list = [], [], []
    for dim in range(d):
        sym_a, valid_a, thresholds = cdf_quantize(xa[:, dim], ql, alpha=alpha)
        sym_b = np.digitize(xb[:, dim], thresholds)
        bits_a_list.append(gray_encode_array(sym_a, ql))
        bits_b_list.append(gray_encode_array(sym_b, ql))
        valid_list.append(valid_a)

    bits_a = np.concatenate(bits_a_list, axis=1)
    bits_b = np.concatenate(bits_b_list, axis=1)
    valid = np.stack(valid_list, axis=1).all(axis=1)
    bits_a, bits_b = bits_a[valid], bits_b[valid]
    xe_valid = xe[valid]

    powers = 2 ** np.arange(total_bits - 1, -1, -1)
    w = bits_a @ powers
    v = bits_b @ powers

    return {"w": w, "v": v, "ze": xe_valid, "q": q, **compute_mi_from_joint(w, v, q)}


def eval_vpq(model, snr_ab, snr_eve, corr_eve, max_batches, device):
    """VPQ: sample W, V from soft probabilistic encoder distributions."""
    dm = make_datamodule(snr_ab, snr_eve, corr_eve)
    dm.setup()
    wdim = model.wdim
    all_w, all_v, all_ze = [], [], []
    for i, batch in enumerate(dm.test_dataloader()):
        if i >= max_batches:
            break
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch_dev)
        all_w.append(Categorical(probs=out["p_alice"]).sample().cpu().numpy())
        all_v.append(Categorical(probs=out["p_bob"]).sample().cpu().numpy())
        all_ze.append(batch["xe"].numpy())
    w = np.concatenate(all_w)
    v = np.concatenate(all_v)
    ze = np.concatenate(all_ze)
    return {"w": w, "v": v, "ze": ze, "q": wdim, **compute_mi_from_joint(w, v, wdim)}


def eval_feature_baseline(model, snr_ab, snr_eve, corr_eve, max_batches, device, b=1):
    """Feature-based baseline (MIAE/DAAE): extract features -> CDF quantize -> composite symbol."""
    dm = make_datamodule(snr_ab, snr_eve, corr_eve)
    dm.setup()
    za, zb, ze = extract_features(model, dm.test_dataloader(), device, max_batches=max_batches)
    w, v, q = features_to_composite_symbols(za, zb, b=b)
    return {"w": w, "v": v, "ze": ze, "q": q, **compute_mi_from_joint(w, v, q)}


def sample_w_v_for_kmr(model, snr_ab, snr_eve, corr_eve, max_batches, device):
    """Collect (W, V) sample arrays for RS reconciliation."""
    dm = make_datamodule(snr_ab, snr_eve, corr_eve)
    dm.setup()
    all_w, all_v = [], []
    for i, batch in enumerate(dm.test_dataloader()):
        if i >= max_batches:
            break
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            out = model(batch_dev)
        all_w.append(Categorical(probs=out["p_alice"]).sample([100]).cpu().flatten().numpy())
        all_v.append(Categorical(probs=out["p_bob"]).sample([100]).cpu().flatten().numpy())
    w = np.concatenate(all_w)
    v = np.concatenate(all_v)
    idx = np.random.permutation(len(w))
    return w[idx], v[idx]


# ================================================================== #
#  Eve leakage estimator
# ================================================================== #


def make_eve_estimator(d, q):
    """Fresh untrained MLP classifier with Eve encoder architecture (8x2048 BN)."""
    return MLPEncDec(
        in_size=(1, d),
        out_dim=q,
        num_layers=8,
        hidden_size=2048,
        batch_norm=True,
        dropout=0.0,
    )


def estimate_leakage(result, device):
    """Add I_WZ, the maximal leakage and C_SK to a result dict in-place."""
    if result["q"] > 256 or result.get("ze") is None:
        return result
    result["I_WZ"], result["L_max"] = estimate_mi_wz(
        result["ze"],
        result["w"],
        result["q"],
        make_eve_estimator(CHANNEL_DIM, result["q"]),
        device,
        return_maxleak=True,
    )
    result["C_SK"] = max(0.0, result["I_WV"] - result["I_WZ"])
    return result


# ================================================================== #
#  Subcommand: snr — SNR sensitivity sweep
# ================================================================== #


def _print_snr_line(r, with_leakage):
    if with_leakage and "I_WZ" in r:
        print(
            f"I(W;V)={r['I_WV']:.3f}  I(W;Z)={r['I_WZ']:.3f}  "
            f"L_max={r.get('L_max', float('nan')):.3f}  C_SK={r['C_SK']:.3f}"
        )
    else:
        print(f"I(W;V)={r['I_WV']:.3f}  H(W)={r['H_W']:.3f}  p_e={r['p_e']:.4f}")


def cmd_snr(args):
    """SNR sensitivity sweep across methods and SNR_ab points."""
    log_dir = os.path.abspath(args.log_dir)
    wdims = [int(w) for w in args.wdims.split(",")] if args.wdims else WDIMS
    snr_ab_list = [float(s) for s in args.snr_ab.split(",")]
    methods = args.methods.split(",") if args.methods else ["vpq", "conv_kg", "miae", "daae"]
    corr_eve = args.scenario == "corr_eve"
    with_leakage = (args.scenario != "no_eve") or args.eve_leakage
    snr_eve = args.snr_eve

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_data = {}  # {method_label: {snr_ab: result_dict_without_raw}}

    def _eval_method_across_snr(label, eval_fn):
        """Run eval_fn(snr_ab) for each SNR point and collect stripped results."""
        all_data[label] = {}
        for snr_ab in snr_ab_list:
            print(f"  SNR_ab={snr_ab:.0f}dB ...", end=" ", flush=True)
            r = eval_fn(snr_ab)
            if with_leakage:
                estimate_leakage(r, DEVICE)
            _print_snr_line(r, with_leakage)
            # Symbol and observation arrays are megabytes per point and
            # regenerate from the checkpoint.
            all_data[label][snr_ab] = {k: val for k, val in r.items() if k not in ("w", "v", "ze")}

    # ---- VPQ ----
    if "vpq" in methods:
        for wdim in wdims:
            ckpt = get_vpq_ckpt(log_dir, args.scenario, wdim)
            if ckpt is None:
                print(f"  [skip] VPQ {args.scenario} W={wdim}: no checkpoint found")
                continue
            print(f"\nLoading VPQ W={wdim} from {os.path.relpath(ckpt, log_dir)}", flush=True)
            model = VPQ.load_from_checkpoint(ckpt, map_location=DEVICE).to(DEVICE).eval()
            _eval_method_across_snr(
                f"VPQ W={wdim}",
                lambda s, m=model: eval_vpq(m, s, snr_eve, corr_eve, args.max_batches, DEVICE),
            )
            del model
            torch.cuda.empty_cache()

    # ---- Conv. KG (parameter-free) ----
    if "conv_kg" in methods:
        print("\nEvaluating Conv. KG (b=1) ...", flush=True)
        _eval_method_across_snr(
            "Conv. KG (b=1)",
            lambda s: eval_conv_kg(s, snr_eve, corr_eve, args.max_batches),
        )

    # ---- MIAE / DAAE ----
    for method, module_cls in [("miae", MIAELitModule), ("daae", DAAELitModule)]:
        if method not in methods:
            continue
        ckpt = get_baseline_ckpt(log_dir, method)
        if ckpt is None:
            print(f"  [skip] {method.upper()}: no checkpoint found")
            continue
        label = "MIAE (M=8)" if method == "miae" else "DAAE (M=8)"
        print(f"\nLoading {label} from {os.path.relpath(ckpt, log_dir)}", flush=True)
        model = module_cls.load_from_checkpoint(ckpt, map_location=DEVICE).to(DEVICE).eval()
        _eval_method_across_snr(
            label,
            lambda s, m=model: eval_feature_baseline(
                m, s, snr_eve, corr_eve, args.max_batches, DEVICE
            ),
        )
        del model
        torch.cuda.empty_cache()

    # ---- Output ----
    scenario_label = {
        "no_eve": "no_eve",
        "uncorr_eve": "uncorr_eve",
        "corr_eve": f"corr_eve (SNR_eve={snr_eve:.0f}dB)",
    }[args.scenario]
    print(f"\n{'=' * 80}")
    print(f"  SNR Sweep — {scenario_label}")
    print(f"{'=' * 80}\n")

    headers = ["Method", "SNR_ab", "q", "H/Hmax", "p_e", "I(W;V)"]
    if with_leakage:
        headers += ["I(W;Z)", "L_max", "C_SK"]
    rows = []
    for label, snr_results in all_data.items():
        for snr_ab in snr_ab_list:
            r = snr_results.get(snr_ab)
            if r is None:
                continue
            row = [
                label,
                f"{snr_ab:.0f}",
                r["q"],
                f"{r['uniformity']:.3f}",
                f"{r['p_e']:.4f}",
                f"{r['I_WV']:.3f}",
            ]
            if with_leakage:
                for k in ("I_WZ", "L_max", "C_SK"):
                    v = r.get(k, float("nan"))
                    row.append(f"{v:.3f}" if not np.isnan(v) else "--")
            rows.append(row)
    print(tabulate(rows, headers=headers, tablefmt="github"))

    if args.no_save:
        print("\n[--no-save] skipping save")
    else:
        suffix = f"_{args.out_suffix}" if args.out_suffix else ""
        savepath = os.path.join(RESULTS_DIR, f"fading_snr_sweep_{args.scenario}{suffix}.npz")
        np.savez(
            savepath,
            data=all_data,
            snr_ab_list=snr_ab_list,
            snr_eve=snr_eve,
            scenario=args.scenario,
        )
        print(f"\nSaved to {savepath}")


# ================================================================== #
#  Subcommand: kmr — RS reconciliation KMR at fixed test SNR
# ================================================================== #


def cmd_kmr(args):
    """RS code-offset KMR sweep at a fixed test SNR.

    Mixed-SNR models see SNR ~ Uniform[0, 30] dB during training; RS
    reconciliation is evaluated at one fixed test SNR (default 20 dB).
    """
    log_dir = os.path.abspath(args.log_dir)
    wdims = [int(w) for w in args.wdims.split(",")] if args.wdims else WDIMS
    target_rates = [float(r) for r in args.rates.split(",")]
    test_snr = args.test_snr
    scenarios = ["no_eve", "uncorr_eve", "corr_eve"]
    scenario_labels = {"no_eve": "No Eve", "uncorr_eve": "U. Eve", "corr_eve": "C. Eve"}

    os.makedirs(RESULTS_DIR, exist_ok=True)
    kmr_results, sweep_results = {}, {}

    for scenario in scenarios:
        kmr_results[scenario], sweep_results[scenario] = {}, {}
        for wdim in wdims:
            ckpt = get_vpq_ckpt(log_dir, scenario, wdim)
            if ckpt is None:
                print(f"  [skip] {scenario} W={wdim}: no checkpoint found")
                continue

            print(f"  {scenario} W={wdim} @ SNR={test_snr:.0f}dB ...", flush=True)
            model = VPQ.load_from_checkpoint(ckpt, map_location=DEVICE).to(DEVICE)
            w, v = sample_w_v_for_kmr(
                model,
                test_snr,
                args.snr_eve,
                scenario == "corr_eve",
                max_batches=20,
                device=DEVICE,
            )

            rate_kmrs = []
            for r in target_rates:
                kmr = key_reconcile(w, v, wdim, r)
                print(f"    rate={r}, KMR={kmr:.4f}")
                rate_kmrs.append(kmr)
            kmr_results[scenario][wdim] = rate_kmrs

            if args.sweep:
                sw = key_reconcile_sweep(w, v, wdim)
                sweep_results[scenario][wdim] = sw
                print(
                    f"    best: kr={sw['key_rate']:.3f} bits/sym  "
                    f"KMR={sw['kmr']:.4f}  RS({sw['rs_n']},{sw['rs_k']})"
                )

            del model
            torch.cuda.empty_cache()

    if args.no_save:
        print("\n[--no-save] skipping save")
    else:
        savepath = os.path.join(RESULTS_DIR, f"fading_kmr_snr{int(test_snr)}dB.npz")
        np.savez(
            savepath,
            kmr=kmr_results,
            sweep=sweep_results,
            test_snr=test_snr,
            target_key_rate=target_rates,
        )
        print(f"\nSaved to {savepath}")

    print(f"\n{'=' * 70}")
    print(f"  Fading KMR (Key Mismatch Rate) @ SNR_ab={test_snr:.0f}dB")
    print(f"{'=' * 70}\n")
    headers = ["W", "Scenario"] + [f"Rate={r}" for r in target_rates]
    rows = []
    for scenario in scenarios:
        for wdim in wdims:
            vals = kmr_results[scenario].get(wdim)
            if vals is None:
                continue
            rows.append([wdim, scenario_labels[scenario]] + [f"{v:.4f}" for v in vals])
    print(tabulate(rows, headers=headers, tablefmt="github"))

    if args.sweep:
        print(f"\n{'=' * 70}")
        print(f"  RS Sweep: Best achievable rate @ SNR_ab={test_snr:.0f}dB (KMR < 0.1)")
        print(f"{'=' * 70}\n")
        headers_sw = ["W", "Scenario", "Key Rate (bits/sym)", "KMR", "RS(n,k)"]
        rows_sw = []
        for scenario in scenarios:
            for wdim in wdims:
                sw = sweep_results[scenario].get(wdim)
                if sw is None:
                    continue
                rows_sw.append(
                    [
                        wdim,
                        scenario_labels[scenario],
                        f"{sw['key_rate']:.3f}",
                        f"{sw['kmr']:.4f}",
                        f"RS({sw['rs_n']},{sw['rs_k']})",
                    ]
                )
        print(tabulate(rows_sw, headers=headers_sw, tablefmt="github"))


# ================================================================== #
#  CLI
# ================================================================== #


def _add_common_args(p):
    """Args shared by all subcommands."""
    common = p.add_argument_group("common")
    common.add_argument(
        "--log-dir", default=DEFAULT_LOG_DIR, help="Training log root (default: <project>/logs)"
    )
    common.add_argument(
        "--wdims", default=None, help="Comma-separated W dims (default: 16,32,64,128,256)"
    )
    common.add_argument(
        "--no-save", action="store_true", help="Skip writing .npz output (use for smoke tests)"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fading channel evaluation for mixed-SNR trained models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # ----- snr -----
    sub_snr = subparsers.add_parser(
        "snr",
        help="SNR sensitivity sweep across all methods",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub_snr.add_argument(
        "--scenario",
        default="no_eve",
        choices=["no_eve", "uncorr_eve", "corr_eve"],
        help="Eve scenario",
    )
    sweep = sub_snr.add_argument_group("sweep grid")
    sweep.add_argument(
        "--snr-ab", default="0,5,10,15,20,25,30", help="Comma-separated test SNR_ab values (dB)"
    )
    sweep.add_argument(
        "--snr-eve",
        type=float,
        default=0.0,
        help="Eve test SNR (dB), only used for *_eve scenarios",
    )
    sweep.add_argument(
        "--methods", default=None, help="Comma-separated subset of {vpq,conv_kg,miae,daae}"
    )
    sub_snr.add_argument(
        "--eve-leakage",
        action="store_true",
        help="Force I(W;Z) estimation (auto-on for *_eve scenarios)",
    )
    sub_snr.add_argument(
        "--max-batches",
        type=int,
        default=500,
        help="Test batches per SNR point (~2k samples each)",
    )
    sub_snr.add_argument(
        "--out-suffix", default="", help="Suffix appended to output .npz filename"
    )
    _add_common_args(sub_snr)

    # ----- kmr -----
    sub_kmr = subparsers.add_parser(
        "kmr",
        help="RS code-offset KMR at fixed test SNR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub_kmr.add_argument("--test-snr", type=float, default=20.0, help="Test SNR_ab (dB)")
    sub_kmr.add_argument(
        "--snr-eve", type=float, default=0.0, help="Eve test SNR (dB), only used for corr_eve"
    )
    sub_kmr.add_argument(
        "--rates", default="1.0,2.0,3.0,4.0", help="Target key rates (bits/symbol) to evaluate"
    )
    sub_kmr.add_argument(
        "--sweep", action="store_true", help="Also search the best RS rate with KMR < 0.1"
    )
    _add_common_args(sub_kmr)

    args = parser.parse_args()

    if args.command == "snr":
        cmd_snr(args)
    elif args.command == "kmr":
        cmd_kmr(args)


if __name__ == "__main__":
    main()
