"""Fig. 4: turn the stability sweep into a region map and a convergence verdict.

Reads every run under logs/stability_sweep/ from the local .wandb datastore
(see `load_history`); the trajectory and the final state are both taken from
the last logged training epoch.

The intended equilibrium has three parts, and a run reaches it only if all three
hold at the end of training:

  uniform    H(W) >= 0.9 log q          (no mode collapse)
  correlated Pr{W=V} >= 4/q             (the encoders still agree above chance)
  secret     I_VUB - I_VLB >= 0.9 log q (the zero-leakage signature of Remark 1)

where q is the alphabet size.

Beyond the label, two further measures:
  - when a run collapses: first epoch where uniformity drops below the bar and
    never recovers;
  - limit cycles: the spread of H(W) and Pr{W=V} over the later half of the
    adversarial co-training phase, which is flat for a settled run and large for
    an oscillating one.

Usage: python scripts/stability_map.py [--log-dir logs] [--sweep-dir stability_sweep]
"""

import argparse
import glob
import json
import os

import numpy as np
from tabulate import tabulate
from wandb.proto import wandb_internal_pb2 as pb
from wandb.sdk.internal import datastore

CSK_BAR = 0.1  # bits/symbol; every run lands below 0.07 or above 0.52
UNIFORM_BAR = 0.5  # fraction of log|W|, only to name which way a failed run went
# Fine-tune batches (950 epochs x 200). The encoder pair and the predictor
# co-train for the whole fine-tune. The oscillation window is [95000, 190000)
# in logged global steps; the logged step counts the 10,000 pretrain steps, so
# the window spans epochs 475-950.
TOTAL_FT_STEPS = 190_000
FINAL_EPOCH = 999  # a verdict of "ok" needs the full schedule


def load_history(run_dir, keys=None):
    """Per-epoch history of a training run, read from its local wandb files.

    Reads <run_dir>/wandb/{run-*,offline-run-*}/*.wandb of the latest wandb run
    (run directories are named run-<YYYYMMDD_HHMMSS>-<id>); no network access.
    Returns one dict per logged epoch row, in log order: all logged metrics when
    `keys` is None, otherwise only `keys`, restricted to rows that contain every
    key. Each row contains "epoch". Returns None when the run has no wandb files
    or no rows.
    """
    run_dirs = glob.glob(os.path.join(run_dir, "wandb", "*run-*"))
    hits = []
    for d in sorted(run_dirs, key=lambda p: os.path.basename(p).removeprefix("offline-"), reverse=True):
        hits = sorted(glob.glob(os.path.join(d, "*.wandb")))
        if hits:
            break
    if not hits:
        return None
    ds = datastore.DataStore()
    ds.open_for_scan(hits[-1])
    rows = []
    while True:
        d = ds.scan_data()
        if d is None:
            break
        rec = pb.Record()
        rec.ParseFromString(d)
        if rec.WhichOneof("record_type") != "history":
            continue
        item = {}
        for it in rec.history.item:
            # nested_key is a repeated field: a flat metric arrives as a
            # one-element path, not as `key`.
            name = ".".join(it.nested_key) if it.nested_key else it.key
            try:
                item[name] = json.loads(it.value_json)
            except (json.JSONDecodeError, TypeError):
                pass
        if "epoch" not in item:
            continue
        if keys is not None:
            if not all(k in item for k in keys):
                continue
            item = {k: item[k] for k in keys}
        rows.append(item)
    return rows or None


def series(rows, key):
    """(step, value) pairs for one metric, in log order."""
    s = [(r.get("trainer/global_step", 0), r[key]) for r in rows if key in r]
    return np.asarray(s, dtype=float) if s else np.empty((0, 2))


def collapse_epoch(rows, bar, key="train/Ha_epoch"):
    """First epoch after which uniformity never recovers above the bar."""
    pts = [(r["epoch"], r[key]) for r in rows if key in r and "epoch" in r]
    if not pts:
        return None
    ep = np.asarray([p[0] for p in pts], float)
    val = np.asarray([p[1] for p in pts], float)
    below = val < bar
    if not below.any():
        return None
    # walk back from the end while still below: that run never recovered
    last_ok = np.where(~below)[0]
    idx = 0 if len(last_ok) == 0 else last_ok[-1] + 1
    return float(ep[idx]) if idx < len(ep) else None


def oscillation(rows, key):
    """Spread of a metric over the later half of adversarial co-training.

    Settled runs sit flat here; limit cycles show up as a large spread that does
    not shrink. Measured on the raw logged series over global steps
    [TOTAL_FT_STEPS/2, TOTAL_FT_STEPS).
    """
    s = series(rows, key)
    if len(s) == 0:
        return float("nan")
    m = (s[:, 0] >= TOTAL_FT_STEPS / 2) & (s[:, 0] < TOTAL_FT_STEPS)
    seg = s[m, 1]
    return float(seg.std()) if len(seg) > 5 else float("nan")


def parse_name(name):
    """Recover the swept knob from the run-directory name written by the sweep."""
    parts = name.split("_")
    axis = parts[0]
    W = int(parts[1][1:])
    return axis, W, "_".join(parts[2:])


def final_state(run_dir, rows):
    """Final metrics, from the last logged epoch of the training trajectory.

    The last logged epoch is the model of `last.ckpt`, which evaluation uses. The
    fading source is generated per step, so those values are measured on fresh
    samples.
    """
    if not rows:
        return None, None
    keep, src = {}, None
    for k in ("Ha", "Ha_b", "acc", "mi_vub", "mi_vlb"):
        for suffix, tag in (("_epoch", "epoch"), ("_step", "step")):
            vals = [r[f"train/{k}{suffix}"] for r in rows if f"train/{k}{suffix}" in r]
            if vals:
                keep[f"test/{k}"] = vals[-1]
                src = src or tag
                break
    # "leak_weight" (the adaptive multiplier self.lam) is logged per step, so
    # the final epoch row does not carry it; take the last row that does.
    lam_vals = [r["leak_weight"] for r in rows if "leak_weight" in r]
    keep["leak_weight"] = lam_vals[-1] if lam_vals else float("nan")
    return (keep, src) if src else (None, None)


def load_run(run_dir):
    name = os.path.basename(run_dir.rstrip("/"))
    rows = load_history(run_dir)
    s, src = final_state(run_dir, rows)
    if s is None:
        return None
    axis, W, knob = parse_name(name)
    logW = np.log2(W)
    Ha = s.get("test/Ha", float("nan"))
    Ha_b = s.get("test/Ha_b", float("nan"))
    acc = s.get("test/acc", float("nan"))
    vub, vlb = s.get("test/mi_vub", float("nan")), s.get("test/mi_vlb", float("nan"))
    gap = vub - vlb

    # Theorem 1: a key exists only where C_SK = I(W;V) - I(W;Z) is positive.
    iwv = Ha - Ha_b
    csk = iwv - vub
    if csk >= CSK_BAR:
        label = "ok"
    elif Ha < UNIFORM_BAR * logW:
        label = "entropy-collapse"
    else:
        label = "agreement-collapse"

    # A run that has not reached the last epoch is not called converged (a run
    # can hold for hundreds of epochs and collapse later). Failure labels stand
    # because collapse to a constant symbol does not reverse; "ok" requires the
    # finished schedule.
    epochs = max((r["epoch"] for r in rows), default=None) if rows else None
    if label == "ok" and (epochs or 0) < FINAL_EPOCH:
        label = f"running@{epochs:.0f}" if epochs else "running"

    return {
        "name": name,
        "axis": axis,
        "W": W,
        "knob": knob,
        "src": src,
        "Ha_norm": Ha / logW,
        "iwv": iwv,
        "csk": csk,
        "acc": acc,
        "gap_norm": gap / logW,
        "lam": s.get("leak_weight", float("nan")),
        "label": label,
        "collapse_ep": collapse_epoch(rows, UNIFORM_BAR * logW) if rows else None,
        "osc_Ha": oscillation(rows, "train/Ha_epoch") if rows else float("nan"),
        "osc_acc": oscillation(rows, "train/acc_epoch") if rows else float("nan"),
        "epochs": epochs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.path.join(os.path.dirname(__file__), "..", "logs"))
    ap.add_argument("--sweep-dir", default="stability_sweep")
    args = ap.parse_args()

    root = os.path.join(os.path.abspath(args.log_dir), args.sweep_dir)
    runs = [r for r in (load_run(d) for d in sorted(glob.glob(os.path.join(root, "*")))) if r]
    if not runs:
        print(f"no runs under {root}")
        return
    print(f"{len(runs)} runs under {root}\n")

    # --- Axis A: the region itself ---
    A = [r for r in runs if r["axis"] == "A"]
    if A:
        aws = sorted({int(r["knob"][2:]) for r in A})
        Ws = sorted({r["W"] for r in A})
        for field, fmt in [("label", None), ("Ha_norm", "{:.2f}"), ("acc", "{:.3f}")]:
            grid = []
            for W in Ws:
                row = [f"|W|={W}"]
                for aw in aws:
                    m = [r for r in A if r["W"] == W and r["knob"] == f"aw{aw}"]
                    if not m:
                        row.append("-")
                    elif fmt is None:
                        ep = m[0]["collapse_ep"]
                        row.append(m[0][field] + (f" @{ep:.0f}" if ep is not None else ""))
                    else:
                        row.append(fmt.format(m[0][field]))
                grid.append(row)
            title = {"label": "verdict (@ collapse epoch)", "Ha_norm": "H(W)/log|W|"}.get(
                field, "agreement"
            )
            print(f"=== Axis A — {title} ===")
            print(tabulate(grid, headers=["", *[f"L1={a}" for a in aws]], tablefmt="github"), "\n")

    # --- Axis B: adversarial dynamics ---
    B = [r for r in runs if r["axis"] == "B"]
    if B:
        print("=== Axis B — leakage weight x4 ===")
        print(
            tabulate(
                [
                    [
                        r["W"],
                        r["knob"],
                        f"{r['Ha_norm']:.3f}",
                        f"{r['acc']:.3f}",
                        f"{r['gap_norm']:.3f}",
                        f"{r['lam']:.3g}",
                        f"{r['csk']:.3f}",
                        r["label"],
                        f"{r['osc_Ha']:.3f}",
                        f"{r['osc_acc']:.4f}",
                    ]
                    for r in sorted(B, key=lambda x: (x["W"], x["knob"]))
                ],
                headers=[
                    "|W|",
                    "knob",
                    "H/logW",
                    "agree",
                    "gap/logW",
                    "lambda2",
                    "C_SK",
                    "verdict",
                    "osc H",
                    "osc agree",
                ],
                tablefmt="github",
            ),
            "\n",
        )

    out = os.path.join(os.path.dirname(__file__), "..", "results", "data", "stability_map.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, runs=np.asarray(runs, dtype=object))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
