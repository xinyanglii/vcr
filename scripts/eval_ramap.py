"""RA-map evaluation on the synthesized DeepMIMO data.

VPQ metrics (Table IV) and RS reconciliation (Sec. IV-C), for the no-Eve,
uncorrelated-Eve and correlated-Eve checkpoints under logs/.

Usage:
  python scripts/eval_ramap.py vpq
  python scripts/eval_ramap.py kmr [--sweep]
"""

import argparse
import os

import autoroot  # noqa: F401
import lightning as L
import numpy as np
import torch
from tabulate import tabulate

# Avoid "Too many open files" across many scenario/wdim iterations.
torch.multiprocessing.set_sharing_strategy("file_system")

from src.data.ramap_datamodule import RAMAPDataModule
from src.models.key_reconcile import get_w_v, key_reconcile, key_reconcile_sweep
from src.models.vpq_module import VariationalProbabilisticQuantizationLitModule as VPQ
from src.utils.ckpt import latest_last_ckpt

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DEFAULT_LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
DEFAULT_WDIM = 16
DEFAULT_KMR_RATES = "1.0,2.0,3.0,4.0"

L.seed_everything(10)

DATASET = "ramap"
EVE_TAG = "ramap_eve"
UNCORR_EVE = {"range": 5, "angle": 10}

# Eve uncertainty configurations tested in training. (0, 0) is the attacker
# with perfect position knowledge.
RAMAP_CORR_EVE_CONFIGS = [{"range": 0, "angle": 0}] + [
    {"range": r, "angle": a} for r in [1, 3, 5, 10] for a in [5, 10, 15]
]
# Correlated-Eve cases of the KMR table: perfect knowledge and tight uncertainty.
KMR_CORR_EVE_CONFIGS = [
    {"range": 0, "angle": 0},
    {"range": 1, "angle": 5},
]


# ================================================================== #
#  Checkpoint path helpers
# ================================================================== #


def resolve_last_ckpt(ckpt_dir):
    """Resolve the checkpoint file inside a run's checkpoints directory.

    Returns the mtime-newest ``last*.ckpt`` as a string; when the directory
    holds none, the plain ``last.ckpt`` path (which does not exist), so
    callers' existence checks skip the run.
    """
    try:
        return str(latest_last_ckpt(ckpt_dir))
    except FileNotFoundError:
        return os.path.join(ckpt_dir, "last.ckpt")


def get_ramap_ckpt(log_dir, scenario, wdim, eve_config=None):
    """Build RA map checkpoint path.

    Args:
        log_dir: root log directory.
        scenario: "no_eve", "uncorr_eve", or "corr_eve".
        wdim: alphabet size.
        eve_config: dict with "range" and "angle" keys (for eve scenarios).
    """
    if scenario == "no_eve":
        return resolve_last_ckpt(os.path.join(log_dir, DATASET, f"W{wdim}", "checkpoints"))
    corr = scenario == "corr_eve"
    cfg = eve_config or UNCORR_EVE
    return resolve_last_ckpt(
        os.path.join(
            log_dir,
            EVE_TAG,
            f"correlated_eve={corr}",
            f"eve_range_uncertainty={cfg['range']}",
            f"eve_angle_uncertainty={cfg['angle']}",
            f"W{wdim}",
            "checkpoints",
        )
    )


def load_ramap_model(ckpt_path):
    """Load VPQ model from checkpoint."""
    return VPQ.load_from_checkpoint(ckpt_path, map_location=DEVICE).to(DEVICE)


def load_ramap_datamodule(ckpt_path, data_dir=None):
    """Load data module from checkpoint.

    `map_location="cpu"` because a checkpoint records the device its tensors were
    on: one trained with `trainer.devices=[5]` stores `cuda:5`, which fails to
    deserialize whenever fewer devices are visible than that index implies. The
    datamodule holds only hyperparameters, so the CPU is the right place for it.
    `data_dir` replaces the data directory stored in the checkpoint.
    """
    kwargs = {} if data_dir is None else {"data_dir": data_dir}
    return RAMAPDataModule.load_from_checkpoint(ckpt_path, map_location="cpu", **kwargs)


# ================================================================== #
#  Test helper
# ================================================================== #


def test_model(ckpt_path, data_dir=None):
    """Load model and run Lightning test, returning metrics dict."""
    model = load_ramap_model(ckpt_path)
    data_module = load_ramap_datamodule(ckpt_path, data_dir)
    trainer = L.Trainer(accelerator="auto", devices=1, enable_progress_bar=False, logger=False)
    res = trainer.test(model, datamodule=data_module, verbose=False)[0]
    del model
    torch.cuda.empty_cache()
    return res


# ================================================================== #
#  Subcommand: vpq — VPQ metrics across scenarios
# ================================================================== #


def cmd_vpq(args):
    """Evaluate VPQ models: H(W), acc, I_VLB, I_VUB for RA map scenarios."""
    log_dir = os.path.abspath(args.log_dir)
    wdim = args.wdim

    all_rows = []
    print(f"\n--- {DATASET} ---")

    # No Eve
    ckpt = get_ramap_ckpt(log_dir, "no_eve", wdim)
    if os.path.exists(ckpt):
        print(f"  No Eve W={wdim} ...", flush=True)
        r = test_model(ckpt, args.data_dir)
        all_rows.append(
            [
                DATASET,
                "No Eve",
                "--",
                "--",
                f"{r['test/Ha']:.3f}",
                f"{r['test/acc']:.4f}",
                "--",
                "--",
            ]
        )
    else:
        print(f"  [skip] No Eve: {ckpt} not found")

    # Uncorrelated Eve
    ckpt = get_ramap_ckpt(log_dir, "uncorr_eve", wdim)
    if os.path.exists(ckpt):
        cfg = UNCORR_EVE
        print(f"  Uncorr Eve (r={cfg['range']}, a={cfg['angle']}) ...", flush=True)
        r = test_model(ckpt, args.data_dir)
        all_rows.append(
            [
                DATASET,
                "U. Eve",
                cfg["range"],
                cfg["angle"],
                f"{r['test/Ha']:.3f}",
                f"{r['test/acc']:.4f}",
                f"{r['test/mi_vlb']:.3f}",
                f"{r['test/mi_vub']:.3f}",
            ]
        )
    else:
        print("  [skip] Uncorr Eve: checkpoint not found")

    # Correlated Eve (includes the perfect-knowledge (0, 0) attacker).
    for cfg in RAMAP_CORR_EVE_CONFIGS:
        ckpt = get_ramap_ckpt(log_dir, "corr_eve", wdim, eve_config=cfg)
        if os.path.exists(ckpt):
            print(f"  Corr Eve (r={cfg['range']}, a={cfg['angle']}) ...", flush=True)
            r = test_model(ckpt, args.data_dir)
            all_rows.append(
                [
                    DATASET,
                    "C. Eve",
                    cfg["range"],
                    cfg["angle"],
                    f"{r['test/Ha']:.3f}",
                    f"{r['test/acc']:.4f}",
                    f"{r['test/mi_vlb']:.3f}",
                    f"{r['test/mi_vub']:.3f}",
                ]
            )
        else:
            print(f"  [skip] Corr Eve (r={cfg['range']}, a={cfg['angle']}): not found")

    # Print table
    headers = ["Dataset", "Scenario", "dR", "dA", "H(W)", "acc", "I_VLB", "I_VUB"]
    print(f"\n{'=' * 70}")
    print("  RA Map VPQ Metrics")
    print(f"{'=' * 70}\n")
    print(tabulate(all_rows, headers=headers, tablefmt="github"))

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results", "data")
    os.makedirs(out_dir, exist_ok=True)
    stem = "ramap_vpq_metrics"
    np.savez(os.path.join(out_dir, f"{stem}.npz"), rows=all_rows, headers=headers)
    print(f"\nSaved to {out_dir}/{stem}.npz")


# ================================================================== #
#  Subcommand: kmr — RS reconciliation KMR sweep
# ================================================================== #


def cmd_kmr(args):
    """RS code-offset reconciliation KMR sweep for RA map scenarios."""
    log_dir = os.path.abspath(args.log_dir)
    wdim = args.wdim
    target_key_rate = [float(r) for r in args.rates.split(",")]
    default_rates = [float(r) for r in DEFAULT_KMR_RATES.split(",")]

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results", "data")
    os.makedirs(out_dir, exist_ok=True)

    all_rows = []
    savepath = os.path.join(out_dir, f"{DATASET}_kmr.npz")

    # Load cached. `<key>__rates` entries are sidecars holding the rate
    # grid the cached values were computed at.
    kmr_cache = {}
    if os.path.exists(savepath):
        res = np.load(savepath, allow_pickle=True)
        for key in res.files:
            if key.endswith("__rates"):
                kmr_cache[key] = np.asarray(res[key], dtype=float)
            else:
                kmr_cache[key] = res[key].item()

    def rates_match(cache_key):
        """A cached entry is served only for the rate grid it was computed
        at: the sidecar when one exists, the script default otherwise."""
        stored = kmr_cache.get(f"{cache_key}__rates")
        if stored is None:
            return target_key_rate == default_rates
        return len(stored) == len(target_key_rate) and np.allclose(stored, target_key_rate)

    scenarios = [
        ("no_eve", "No Eve", None),
        ("uncorr_eve", "U. Eve", UNCORR_EVE),
    ]
    for cfg in KMR_CORR_EVE_CONFIGS:
        scenarios.append(("corr_eve", f"C. Eve (r={cfg['range']},a={cfg['angle']})", cfg))

    for scenario, label, eve_cfg in scenarios:
        cache_key = f"{scenario}_{eve_cfg}" if eve_cfg else scenario
        if (
            not args.no_cache
            and cache_key in kmr_cache
            and wdim in kmr_cache[cache_key]
            and rates_match(cache_key)
        ):
            print(f"  [cached] {DATASET} {label} W={wdim}")
            vals = kmr_cache[cache_key][wdim]
        else:
            ckpt = get_ramap_ckpt(log_dir, scenario, wdim, eve_config=eve_cfg)
            if not os.path.exists(ckpt):
                print(f"  [skip] {DATASET} {label}: checkpoint not found")
                continue

            print(f"  KMR sweep: {DATASET} {label} W={wdim} ...", flush=True)
            model = load_ramap_model(ckpt)
            data_module = load_ramap_datamodule(ckpt, args.data_dir)
            w, v = get_w_v(model, data_module)

            vals = []
            for r in target_key_rate:
                kmr = key_reconcile(w, v, wdim, r)
                print(f"    rate={r}, KMR={kmr:.4f}")
                vals.append(kmr)

            if cache_key not in kmr_cache:
                kmr_cache[cache_key] = {}
            kmr_cache[cache_key][wdim] = vals
            kmr_cache[f"{cache_key}__rates"] = np.asarray(target_key_rate, dtype=float)

            del model
            torch.cuda.empty_cache()
            np.savez(savepath, **kmr_cache)

        all_rows.append([DATASET, label] + [f"{v:.4f}" for v in vals])

    # Print summary
    headers = ["Dataset", "Scenario"] + [f"Rate={r}" for r in target_key_rate]
    print(f"\n{'=' * 70}")
    print("  RA Map KMR (Key Mismatch Rate) Results")
    print(f"{'=' * 70}\n")
    print(tabulate(all_rows, headers=headers, tablefmt="github"))

    # RS sweep for best achievable rate
    if args.sweep:
        print(f"\n{'=' * 70}")
        print("  RS Sweep: Best achievable key rate (KMR < 0.1)")
        print(f"{'=' * 70}\n")
        headers_sw = ["Dataset", "Scenario", "Key Rate (bits/sym)", "KMR", "RS(n,k)"]
        rows_sw = []
        for scenario, label, eve_cfg in [
            ("no_eve", "No Eve", None),
            ("uncorr_eve", "U. Eve", UNCORR_EVE),
        ]:
            ckpt = get_ramap_ckpt(log_dir, scenario, wdim, eve_config=eve_cfg)
            if not os.path.exists(ckpt):
                continue
            print(f"  Sweep: {DATASET} {label} ...", flush=True)
            model = load_ramap_model(ckpt)
            data_module = load_ramap_datamodule(ckpt, args.data_dir)
            w, v = get_w_v(model, data_module)
            sw = key_reconcile_sweep(w, v, wdim)
            rows_sw.append(
                [
                    DATASET,
                    label,
                    f"{sw['key_rate']:.3f}",
                    f"{sw['kmr']:.4f}",
                    f"RS({sw['rs_n']},{sw['rs_k']})",
                ]
            )
            del model
            torch.cuda.empty_cache()

        print(tabulate(rows_sw, headers=headers_sw, tablefmt="github"))


# ================================================================== #
#  CLI
# ================================================================== #


def main():
    parser = argparse.ArgumentParser(description="RA map evaluation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument(
            "--log-dir",
            default=DEFAULT_LOG_DIR,
            help="Root directory containing training logs",
        )
        p.add_argument(
            "--wdim",
            type=int,
            default=DEFAULT_WDIM,
            help="Alphabet size (default: 16)",
        )
        p.add_argument(
            "--data-dir",
            default=None,
            help="RA-map data directory; replaces the one stored in the checkpoint",
        )

    # vpq
    sub_vpq = subparsers.add_parser("vpq", help="VPQ metrics (H, acc, VLB, VUB)")
    add_common(sub_vpq)

    # kmr
    sub_kmr = subparsers.add_parser("kmr", help="RS reconciliation KMR sweep")
    add_common(sub_kmr)
    sub_kmr.add_argument("--rates", default=DEFAULT_KMR_RATES, help="Target key rates")
    sub_kmr.add_argument("--sweep", action="store_true", help="Also run key_reconcile_sweep")
    sub_kmr.add_argument(
        "--no-cache",
        action="store_true",
        help="Recompute every entry instead of serving the cache (results are still written)",
    )

    args = parser.parse_args()

    if args.command == "vpq":
        cmd_vpq(args)
    elif args.command == "kmr":
        cmd_kmr(args)


if __name__ == "__main__":
    main()
