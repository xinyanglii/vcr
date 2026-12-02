"""
Information-theoretic metrics for key generation evaluation.

- compute_mi_from_joint(w, v, q): I(W; V) from empirical samples.
- estimate_mi_wz(ze, w, q, device): I(W; Z_E) via variational lower bound.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def compute_mi_from_joint(w, v, q):
    """Compute I(W; V) and related metrics from empirical samples.

    Args:
        w, v: 1D integer arrays, values in {0, ..., q-1}.
              W = Alice's quantized output, V = Bob's.
        q: alphabet size.

    Returns:
        dict with I_WV, H_W, H_max, uniformity, p_e, R_univ.
    """
    w = np.asarray(w, dtype=int)
    v = np.asarray(v, dtype=int)

    # Empirical joint histogram P(W, V)
    joint = np.bincount(w * q + v, minlength=q * q).reshape(q, q).astype(float)
    joint = joint / joint.sum()

    pw = joint.sum(axis=1)  # P(W)
    pv = joint.sum(axis=0)  # P(V)

    # Entropies (bits)
    eps = 1e-12
    H_W = -np.sum(pw[pw > eps] * np.log2(pw[pw > eps]))
    H_V = -np.sum(pv[pv > eps] * np.log2(pv[pv > eps]))
    H_WV = -np.sum(joint[joint > eps] * np.log2(joint[joint > eps]))
    I_WV = H_W + H_V - H_WV

    # Symbol error rate
    p_e = 1.0 - np.trace(joint)

    # R*_univ = (1 - h_q(p_e)) * log2(q) (Theorem 2)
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


def estimate_mi_wz(
    ze,
    w,
    q,
    model,
    device,
    epochs=100,
    batch_size=2048,
    patience=10,
    return_logp=False,
    return_maxleak=False,
):
    """Estimate I(W; Z_E) in bits via variational lower bound.

    Trains the given model from scratch as a classifier p_psi(W | Z_E),
    then computes:

        I_VLB = H(W) + E[log p_psi(W | Z_E)]

    The caller should pass a freshly initialized model matching the Eve
    encoder architecture used during training (e.g. MLPEncDec for fading,
    TransformerEncDec for RA maps). This ensures the estimator has the
    same capacity as the adversary.

    Args:
        ze: numpy array (N, ...) — Eve's raw observations.
        w:  numpy array (N,) int — Alice's quantized symbols in {0..q-1}.
        q:  alphabet size.
        model: nn.Module — fresh (untrained) classifier, maps ze → (q,) logits.
        device: torch device.

    The same predictor gives the maximal leakage of Issa, Wagner and Kamath
    (IEEE Trans. Inf. Theory, 2020, doi 10.1109/tit.2019.2962804),

        L(W -> Z) = log sum_z max_w P(z|w) = log E_Z[ max_w P(w|Z) / P(w) ],

    whose operational meaning is the multiplicative gain, over blind guessing,
    in the probability of correctly guessing any function of W from Z. Unlike
    I(W;Z) it is a worst-case rather than an average-case quantity, and being a
    maximum it is the more sensitive of the two to how well p_psi is fitted.

    Args (cont.):
        return_logp: if True, also return the per-sample natural-log
            probabilities log p_psi(w_i | z_i), which give H(W|Z) and its
            variance via `conditional_entropy_stats`, together with the maximal
            leakage.
        return_maxleak: if True, return the maximal leakage beside I(W;Z).

    Returns:
        float: I(W; Z_E) lower bound in bits (>= 0);
        (float, float) with `return_maxleak`;
        (float, np.ndarray, float) with `return_logp`.
    """
    ze = np.asarray(ze, dtype=np.float32)
    w = np.asarray(w, dtype=np.int64)
    N = len(ze)

    # 80/20 train-val split
    perm = np.random.permutation(N)
    split = int(0.8 * N)
    ze_t = torch.from_numpy(ze)
    w_t = torch.from_numpy(w)

    train_dl = DataLoader(
        TensorDataset(ze_t[perm[:split]], w_t[perm[:split]]),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_dl = DataLoader(
        TensorDataset(ze_t[perm[split:]], w_t[perm[split:]]),
        batch_size=batch_size,
    )

    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Train with early stopping
    best_loss, wait, best_state = float("inf"), 0, None
    for ep in range(epochs):
        model.train()
        for zb, wb in train_dl:
            zb, wb = zb.to(device), wb.to(device)
            opt.zero_grad()
            F.cross_entropy(model(zb), wb).backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            val_loss = np.mean(
                [F.cross_entropy(model(zb.to(device)), wb.to(device)).item() for zb, wb in val_dl]
            )
        if val_loss < best_loss - 1e-4:
            best_loss, wait = val_loss, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
        model = model.to(device)

    counts = np.bincount(w, minlength=q)
    p = counts / counts.sum()
    H_W = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    # The maximum in L runs over the support of W: a symbol the encoder never
    # emits is not one Eve can guess, and admitting it makes the ratio
    # p(w|z)/p(w) unbounded. Symbols outside the support are masked out.
    support = torch.as_tensor(p > 0, device=device)
    log_p = torch.as_tensor(np.log(np.maximum(p, 1e-300)), dtype=torch.float32, device=device)

    # I_VLB = H(W) + E[log p_psi(W | Z_E)], and the maximal leakage of
    # Issa-Wagner-Kamath in the form L = log E_Z[max_w p(w|Z) / p(w)], both from
    # the same predictor. The ratio is taken inside the batch loop because its
    # argmax is not the argmax of p(w|z) unless W is uniform.
    model.eval()
    log_probs, log_ratio = [], []
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            logp_b = F.log_softmax(model(ze_t[s:e].to(device)), dim=-1)
            log_probs.append(logp_b[range(e - s), w_t[s:e]].cpu())
            ratio = logp_b - log_p
            log_ratio.append(ratio.masked_fill(~support, -float("inf")).max(dim=-1).values.cpu())

    logp = torch.cat(log_probs).numpy()
    mean_logp = logp.mean() / np.log(2)  # nats → bits

    r = torch.cat(log_ratio)
    mxl = float(torch.logsumexp(r, 0) - np.log(len(r))) / np.log(2)

    mi = max(0.0, H_W + mean_logp)
    if return_logp:
        return mi, logp, mxl
    return (mi, mxl) if return_maxleak else mi


def conditional_entropy_stats(logp_wz):
    """Mean and variance of the surprisal -log2 p(w|z), in bits and bits^2.

    The mean estimates H(W|Z) and the variance is the conditional entropy
    variance V(W|Z) that sets the finite-blocklength penalty of privacy
    amplification.

    Args:
        logp_wz: per-sample natural-log conditional probabilities log p(w_i|z_i).
    """
    s = -np.asarray(logp_wz, dtype=np.float64) / np.log(2)
    return float(s.mean()), float(s.var())
