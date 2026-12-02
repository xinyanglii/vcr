"""Closed-form checks for the variational MI / maximal-leakage estimator.

The channel: W uniform on {0..q-1}, Z = W with probability 1-eps and uniform
otherwise, so

    p(w|z)   = (1-eps) 1{w=z} + eps/q,
    L(W->Z)  = log2( q(1-eps) + eps ),
    I(W;Z)   = log2 q - H( p(.|z) ).

`estimate_mi_wz` is fed the exact posterior through a fixed-output model and
an exact empirical joint (integer counts per (w, z) cell), so both returned
quantities must match the closed forms to float precision — the ratio max is
the same for every z and no sampling noise enters.
"""

import numpy as np
import torch
from torch import nn

from src.utils.metrics import compute_mi_from_joint, estimate_mi_wz


class _FixedPosterior(nn.Module):
    """Return log p(w|z) from a fixed table.

    The dummy parameter exists only so the estimator can construct its
    optimizer; gradients through the table are zero, so the "training" the
    estimator runs leaves the outputs unchanged.
    """

    def __init__(self, posterior):
        super().__init__()
        table = torch.log(torch.clamp(torch.as_tensor(posterior, dtype=torch.float32), min=1e-30))
        self.register_buffer("table", table)
        self._dummy = nn.Parameter(torch.zeros(1))

    def forward(self, z):
        idx = z.long().view(-1)
        return self.table[idx] + 0.0 * self._dummy


def _eps_channel(q, eps, scale, keep_w=None):
    """Exact empirical joint of the eps-channel.

    Each (w, z) cell appears `scale * p(z|w)` times, which the caller chooses
    to be an integer. `keep_w` restricts the emitted symbols (for the
    support-mask test); the posterior table always covers all q symbols.
    """
    p_zw = np.full((q, q), eps / q) + (1 - eps) * np.eye(q)
    counts = np.round(scale * p_zw).astype(int)
    assert np.allclose(counts, scale * p_zw), "pick (eps, scale) with integer cells"
    ws, zs = [], []
    for w in keep_w if keep_w is not None else range(q):
        for z in range(q):
            ws += [w] * counts[w, z]
            zs += [z] * counts[w, z]
    posterior = np.full((q, q), eps / q) + (1 - eps) * np.eye(q)  # p(w|z) by symmetry
    return np.array(ws), np.array(zs, dtype=np.float32).reshape(-1, 1), posterior


def _run(q, eps, scale, keep_w=None):
    w, ze, posterior = _eps_channel(q, eps, scale, keep_w)
    model = _FixedPosterior(posterior)
    return estimate_mi_wz(
        ze, w, q, model, device="cpu", epochs=2, batch_size=16, return_maxleak=True
    )


def test_maxleak_and_mi_match_closed_form():
    for q, eps, scale in [(4, 0.4, 10), (16, 0.5, 32)]:
        mi, mxl = _run(q, eps, scale)
        mxl_ref = np.log2(q * (1 - eps) + eps)
        p_wz = np.full(q, eps / q)
        p_wz[0] = (1 - eps) + eps / q
        mi_ref = np.log2(q) + np.sum(p_wz * np.log2(p_wz))
        assert abs(mxl - mxl_ref) < 1e-4, (q, eps, mxl, mxl_ref)
        assert abs(mi - mi_ref) < 1e-4, (q, eps, mi, mi_ref)


def test_independent_channel_gives_zero():
    mi, mxl = _run(4, 1.0, 4)
    assert abs(mi) < 1e-6
    assert abs(mxl) < 1e-4


def test_maxleak_restricted_to_support():
    """A symbol the encoder never emits must not enter the max: unmasked, the
    ratio p(w|z)/p(w) is unbounded there."""
    q, eps, scale = 4, 0.4, 10
    keep = [0, 1, 2]
    mi, mxl = _run(q, eps, scale, keep_w=keep)
    assert np.isfinite(mxl)
    # Reference over the emitted support: p_hat(w) = 1/3 on {0,1,2}; the
    # z-marginal counts follow from the kept rows of the count table.
    p_hat = 1.0 / len(keep)
    posterior = np.full((q, q), eps / q) + (1 - eps) * np.eye(q)
    z_counts = np.array([9, 9, 9, 3], dtype=float)
    ratios = posterior[:, keep].max(axis=1) / p_hat
    mxl_ref = np.log2((z_counts * ratios).sum() / z_counts.sum())
    assert abs(mxl - mxl_ref) < 1e-4, (mxl, mxl_ref)


# ------------------------------------------------------------------ #
#  compute_mi_from_joint — closed-form pins
# ------------------------------------------------------------------ #


def test_mi_perfect_agreement_uniform():
    """W = V uniform on q symbols: I(W;V) = log2 q, p_e = 0, R_univ = log2 q."""
    q = 8
    w = np.repeat(np.arange(q), 50)
    r = compute_mi_from_joint(w, w.copy(), q)
    assert abs(r["I_WV"] - 3.0) < 1e-9
    assert abs(r["H_W"] - 3.0) < 1e-9
    assert abs(r["uniformity"] - 1.0) < 1e-9
    assert r["p_e"] == 0.0
    assert r["R_univ"] == r["H_max"] == 3.0


def test_mi_independent_uniform_is_zero():
    """Every (w, v) pair equally often: exact independence, I(W;V) = 0."""
    q = 8
    w = np.repeat(np.arange(q), q)
    v = np.tile(np.arange(q), q)
    r = compute_mi_from_joint(w, v, q)
    assert abs(r["I_WV"]) < 1e-9


def test_runiv_zero_from_qsc_capacity_limit():
    """q-ary symmetric channel at p_e >= 1 - 1/q: (1 - h_q(p_e)) log2 q = 0.

    The independent-uniform joint sits exactly at p_e = 1 - 1/q (with q = 8
    every count is a power of two, so p_e is float-exact); v = w + 1 mod q
    gives p_e = 1.
    """
    q = 8
    w = np.repeat(np.arange(q), q)
    v = np.tile(np.arange(q), q)
    r = compute_mi_from_joint(w, v, q)
    assert r["p_e"] == 1 - 1 / q
    assert r["R_univ"] == 0.0

    w2 = np.repeat(np.arange(q), 10)
    r2 = compute_mi_from_joint(w2, (w2 + 1) % q, q)
    assert r2["p_e"] == 1.0
    assert r2["R_univ"] == 0.0


def _mi_loop_reference(w, v, q):
    """compute_mi_from_joint with the joint built by an explicit Python loop
    over samples — the bit-identity reference for the bincount histogram."""
    w = np.asarray(w, dtype=int)
    v = np.asarray(v, dtype=int)

    joint = np.zeros((q, q))
    for wi, vi in zip(w, v):
        joint[wi, vi] += 1
    joint = joint / joint.sum()

    pw = joint.sum(axis=1)
    pv = joint.sum(axis=0)

    eps = 1e-12
    H_W = -np.sum(pw[pw > eps] * np.log2(pw[pw > eps]))
    H_V = -np.sum(pv[pv > eps] * np.log2(pv[pv > eps]))
    H_WV = -np.sum(joint[joint > eps] * np.log2(joint[joint > eps]))
    I_WV = H_W + H_V - H_WV

    p_e = 1.0 - np.trace(joint)

    H_max = np.log2(q) if q > 1 else 0.0
    if 0 < p_e < 1 - 1 / q and q > 1:
        h2_pe = -p_e * np.log2(p_e) - (1 - p_e) * np.log2(1 - p_e)
        hq_pe = (h2_pe + p_e * np.log2(q - 1)) / H_max
        R_univ = (1 - hq_pe) * H_max
    elif p_e == 0:
        R_univ = H_max
    else:
        R_univ = 0.0

    return {
        "I_WV": I_WV,
        "H_W": H_W,
        "H_max": H_max,
        "uniformity": H_W / H_max if H_max > 0 else 1.0,
        "p_e": p_e,
        "R_univ": R_univ,
    }


def test_bincount_joint_bit_identical_to_loop_reference():
    """Random (w, v): the bincount joint counts equal the Python-loop counts,
    and every returned metric is bit-identical to the loop-built reference."""
    rng = np.random.default_rng(7)
    q, n = 17, 5000
    w = rng.integers(0, q, size=n)
    v = np.where(rng.random(n) < 0.6, w, rng.integers(0, q, size=n))

    counts_ref = np.zeros((q, q))
    for wi, vi in zip(w, v):
        counts_ref[wi, vi] += 1
    counts = np.bincount(w * q + v, minlength=q * q).reshape(q, q).astype(float)
    assert counts.tobytes() == counts_ref.tobytes()

    r = compute_mi_from_joint(w, v, q)
    ref = _mi_loop_reference(w, v, q)
    assert r.keys() == ref.keys()
    for k in ref:
        assert r[k] == ref[k], (k, r[k], ref[k])
