"""Reed-Solomon code-offset key reconciliation (Stage 2).

Given quantized symbols W (Alice) and V (Bob) over GF(q), reconciles
disagreements using RS codes: Alice sends S = C - W (syndrome), Bob
recovers C' = V + S, then RS decoding corrects errors.

Key rate = k/n * log2(q) bits per symbol, where RS(n=q-1, n-2t) corrects
up to t symbol errors.
"""

import os

# galois' numba kernels default to one thread per core. On a many-core host the
# synchronisation swamps the work: the q=16 sweep below takes ~27 s at 4 threads
# and does not finish a single code rate in 100 s unrestricted. Must be set
# before numba is imported, hence before galois.
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import galois  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.distributions.categorical import Categorical  # noqa: E402


def bler(x, y):
    """
    Compute the block error rate.

    Parameters
    ----------
    x : np.ndarray
        Input array of shape (b, n).
    y : np.ndarray
        Output array of shape (b, n).

    Returns
    -------
    ber : float
        Block error rate.
    """
    return np.mean(np.any(x != y, axis=1))


def key_reconcile(w, v, wdim, r):
    """RS code-offset reconciliation at a nominal target rate r (bits/symbol).

    The message length is floored, ``m = int(r * n / log2(q))``, so the code
    actually run can sit below the nominal rate: over GF(16) at n = 15 the
    targets [1, 2, 3, 4] give m = [3, 7, 11, 15], i.e. actual rates
    (m/n) log2(q) = [0.80, 1.87, 2.93, 4.00]. Quote the actual rate, not the
    target, next to any KMR from this function.
    """
    cwlen = wdim - 1
    GF = galois.GF(wdim)

    w = w[: len(w) - (len(w) % cwlen)].reshape(-1, cwlen).view(GF)
    v = v[: len(v) - (len(v) % cwlen)].reshape(-1, cwlen).view(GF)
    num_keys = min(w.shape[0], v.shape[0], 1000)
    w = w[:num_keys]
    v = v[:num_keys]

    m = int(r * cwlen / np.log2(wdim))
    rs = galois.ReedSolomon(cwlen, m, field=GF)
    key = GF.Random((num_keys, rs.k))
    c = rs.encode(key)
    alice_to_bob = c - w
    c_hat = v + alice_to_bob
    key_hat = rs.decode(c_hat)
    return bler(key, key_hat)


def key_reconcile_sweep(w, v, q, max_kmr=0.1):
    """RS code-offset reconciliation, sweeping parity symbols to find best rate.

    Tries different RS(n, m) codes over GF(q) and returns the one with
    highest key rate whose block error rate stays below `max_kmr`.

    Args:
        w, v: symbol arrays from Alice and Bob, 1D int arrays in [0, q).
        q: alphabet size (must be prime power).
        max_kmr: block error rate the operating point must stay under. Blocks
            that fail are discarded after key verification, so a looser bound
            trades reliability for reach: the delivered throughput is
            ``(1 - kmr) * key_rate``. Both are reported so the trade is visible.

    Returns:
        dict with key_rate (bits/symbol), kmr (key mismatch rate), rs_k, rs_n,
        and `curve`: every (rs_k, key_rate, kmr) the sweep visited, so a caller
        can re-select the operating point at another `max_kmr` without decoding
        again.
    """
    n = q - 1  # RS block length
    GF = galois.GF(q)

    # Trim to multiple of n
    length = min(len(w), len(v))
    length = length - (length % n)
    if length == 0:
        return {"key_rate": 0.0, "kmr": 1.0, "rs_k": 0, "rs_n": n, "curve": []}

    w_blocks = w[:length].reshape(-1, n).view(GF)
    v_blocks = v[:length].reshape(-1, n).view(GF)
    num_blocks = w_blocks.shape[0]

    best_kr = 0.0
    best_bler = 1.0
    best_k = 0
    curve = []

    # k=1 is the most error-tolerant code of the family (t=(n-1)/2) and reaches
    # operating points no higher-rate member can.
    for m in range(1, n, max(1, n // 30)):
        try:
            rs = galois.ReedSolomon(n, m, field=GF)
        except ValueError:
            # galois signals an (n, m) the field cannot support with a
            # ValueError; that point is skipped. Encode/decode never raise
            # on valid codes, so everything past construction propagates.
            continue
        key = GF.Random((num_blocks, rs.k))
        c = rs.encode(key)
        s = c - w_blocks
        c_hat = v_blocks + s
        key_hat = rs.decode(c_hat)
        b = bler(key, key_hat)
        kr = (rs.k / n) * np.log2(q)
        curve.append((int(rs.k), float(kr), float(b)))
        if kr > best_kr and b < max_kmr:
            best_kr = kr
            best_bler = b
            best_k = rs.k

    return {"key_rate": best_kr, "kmr": best_bler, "rs_k": best_k, "rs_n": n, "curve": curve}


def get_w_v(model, data_module, max_batches=20):
    """Sample W, V from trained model's categorical distributions.

    For each batch, samples 100x from p_alice and p_bob to produce enough
    symbols for RS reconciliation (1000 blocks * (q-1) symbols per block).

    Args:
        model: trained VPQ LightningModule.
        data_module: fading/ramap datamodule with test_dataloader().
        max_batches: limit iteration for IterableDataset (default 20 = ~4M samples with 100x).

    Returns:
        alice_w, bob_v: numpy arrays of quantized symbols.
    """
    model.eval()
    device = model.device
    data_module.setup()
    test_dl = data_module.test_dataloader()

    alice_w = []
    bob_v = []
    for i, batch in enumerate(test_dl):
        if i >= max_batches:
            break
        for key, value in batch.items():
            batch[key] = value.to(device)
        with torch.no_grad():
            result = model(batch)

        # Sample 100 times from each distribution to get enough symbols
        dist_w = Categorical(probs=result["p_alice"])
        dist_v = Categorical(probs=result["p_bob"])
        w = dist_w.sample([100]).cpu().flatten().numpy()
        v = dist_v.sample([100]).cpu().flatten().numpy()
        alice_w.append(w)
        bob_v.append(v)

    alice_w = np.concatenate(alice_w, axis=0)
    bob_v = np.concatenate(bob_v, axis=0)

    # random shuffle in the same order
    idx = np.random.permutation(len(alice_w))
    alice_w = alice_w[idx]
    bob_v = bob_v[idx]

    return alice_w, bob_v

