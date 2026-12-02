"""Behavioral pins for RS code-offset reconciliation (Stage 2):

- perfect agreement (w == v) reconciles at every rate, fixed or swept;
- with i.i.d. symbol errors at rate p the block failure law is the binomial
  tail P(#errors > t), t = (n - m) // 2, since a block with more than t
  errors can never decode back to the true key;
- the message length is floored from the target rate, so the code actually
  run can sit below the nominal rate: over GF(16) at n = 15 the targets
  [1, 2, 3, 4] give m = [3, 7, 11, 15], the table in `key_reconcile`'s
  docstring.
"""

import numpy as np
from scipy.stats import binom

from src.models import key_reconcile as kr

Q = 16
N = Q - 1  # RS block length


def test_perfect_agreement_zero_kmr_at_every_rate():
    rng = np.random.default_rng(0)
    w = rng.integers(0, Q, size=N * 200)
    for rate in (1.0, 2.0, 3.0, 4.0):
        assert kr.key_reconcile(w, w.copy(), Q, rate) == 0.0


def test_perfect_agreement_sweep_visits_every_code():
    rng = np.random.default_rng(0)
    w = rng.integers(0, Q, size=N * 200)
    out = kr.key_reconcile_sweep(w, w.copy(), Q)
    assert out["kmr"] == 0.0
    assert out["rs_k"] == N - 1  # highest-rate member of the family wins
    assert abs(out["key_rate"] - (N - 1) / N * np.log2(Q)) < 1e-12
    assert len(out["curve"]) == N - 1  # every m in range(1, n) constructs
    assert all(b == 0.0 for _, _, b in out["curve"])


def test_kmr_matches_binomial_tail():
    """i.i.d. symbol errors at p = 0.1, target rate 3 -> RS(15, 11), t = 2:
    KMR converges to 1 - Binom.cdf(2, 15, 0.1) = 0.184."""
    rng = np.random.default_rng(1)
    p_err = 0.1
    num_blocks = 600
    w = rng.integers(0, Q, size=N * num_blocks)
    hit = rng.random(w.size) < p_err
    v = np.where(hit, (w + rng.integers(1, Q, size=w.size)) % Q, w)

    kmr = kr.key_reconcile(w, v, Q, 3.0)
    tail = 1 - binom.cdf(2, N, p_err)
    assert abs(kmr - tail) < 0.05, (kmr, tail)


def test_target_rate_floors_message_length(monkeypatch):
    """GF(16), n = 15, targets [1, 2, 3, 4] -> m = int(r * n / log2 q) = [3, 7, 11, 15]."""
    seen = []
    real = kr.galois.ReedSolomon

    def spy(n, k, **kwargs):
        seen.append((n, k))
        return real(n, k, **kwargs)

    monkeypatch.setattr(kr.galois, "ReedSolomon", spy)
    w = np.arange(N * 20) % Q
    for rate in (1.0, 2.0, 3.0, 4.0):
        kr.key_reconcile(w, w.copy(), Q, rate)
    assert seen == [(15, 3), (15, 7), (15, 11), (15, 15)]
