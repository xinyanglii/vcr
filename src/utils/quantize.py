"""
Quantization and encoding utilities for key generation evaluation.

- CDF-based quantization (Zhang2016 Algorithm 1)
- Gray coding
- Feature extraction from trained models
"""

import numpy as np
import torch

# ================================================================== #
#  Gray code
# ================================================================== #


def gray_encode(n):
    """Integer to Gray code integer."""
    return n ^ (n >> 1)


def gray_encode_array(symbols, num_bits):
    """Encode array of integers to Gray-coded bit arrays.

    Args:
        symbols: shape (N,), integer values in [0, 2^num_bits).
        num_bits: bits per symbol.

    Returns:
        bits: shape (N, num_bits), MSB first.
    """
    gray = symbols ^ (symbols >> 1)
    bits = np.zeros((len(symbols), num_bits), dtype=int)
    for i in range(num_bits):
        bits[:, i] = (gray >> (num_bits - 1 - i)) & 1
    return bits


# ================================================================== #
#  CDF quantization (Zhang2016 Algorithm 1)
# ================================================================== #


def cdf_quantize(x, ql, alpha=0.0):
    """CDF-based multi-bit quantization with optional guard band.

    Per-dimension quantization using empirical CDF thresholds at
    equal-probability quantiles. Gray coding is a separate step
    (`gray_encode_array`), applied exactly once, downstream.

    Args:
        x: observations, shape (N,), one dimension at a time.
        ql: quantization level (bits per sample).
        alpha: guard band width in std units (0 = no guard band).

    Returns:
        symbols: raw level indices, shape (N,), in [0, 2^ql).
        valid: boolean mask, shape (N,), True = not in guard band.
        thresholds: array of 2^ql - 1 thresholds.
    """
    num_levels = 2**ql
    quantile_points = np.linspace(0, 1, num_levels + 1)[1:-1]
    thresholds = np.quantile(x, quantile_points)

    symbols = np.digitize(x, thresholds)

    if alpha > 0:
        sigma = np.std(x)
        valid = np.ones(len(x), dtype=bool)
        for t in thresholds:
            valid &= np.abs(x - t) > alpha * sigma
    else:
        valid = np.ones(len(x), dtype=bool)

    return symbols, valid, thresholds


# ================================================================== #
#  Feature extraction
# ================================================================== #


def extract_features(model, dataloader, device, max_batches=40):
    """Extract continuous features from a trained encoder model.

    Handles both dual-encoder (encoder_alice/encoder_bob) and
    shared-encoder (encoder) architectures.

    Args:
        model: trained LightningModule.
        dataloader: test DataLoader.
        device: torch device.
        max_batches: max batches to iterate.

    Returns:
        za, zb, ze: Alice/Bob features (N, M) and Eve observations (N, d).
    """
    model.eval()
    all_za, all_zb, all_ze = [], [], []
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            if hasattr(model, "encoder_alice"):
                za = model.encoder_alice(batch_dev["xa"])
                zb = model.encoder_bob(batch_dev["xb"])
            else:
                za = model.encoder(batch_dev["xa"])
                zb = model.encoder(batch_dev["xb"])
        all_za.append(za.cpu().numpy())
        all_zb.append(zb.cpu().numpy())
        all_ze.append(batch["xe"].numpy())
    return np.concatenate(all_za), np.concatenate(all_zb), np.concatenate(all_ze)


def features_to_composite_symbols(za, zb, b=1):
    """CDF quantize continuous features and form composite GF(2^(M*b)) symbols.

    Per-dimension CDF quantization on Alice's features, then apply same
    thresholds to Bob. Bits are concatenated into a composite integer symbol.

    Args:
        za, zb: Alice/Bob features, shape (N, M).
        b: quantization bits per feature dimension.

    Returns:
        w, v: composite integer symbols, shape (N,).
        q: alphabet size = 2^(M*b).
    """
    feature_dim = za.shape[1]
    num_levels = 2**b
    quantiles = np.linspace(0, 1, num_levels + 1)[1:-1]

    all_bits_a, all_bits_b = [], []
    for dim in range(feature_dim):
        thresh = np.quantile(za[:, dim], quantiles)
        la = np.digitize(za[:, dim], thresh)
        lb = np.digitize(zb[:, dim], thresh)
        for bit_idx in range(b):
            all_bits_a.append((la >> (b - 1 - bit_idx)) & 1)
            all_bits_b.append((lb >> (b - 1 - bit_idx)) & 1)

    bits_a = np.stack(all_bits_a, axis=1)
    bits_b = np.stack(all_bits_b, axis=1)

    total_bits = feature_dim * b
    q = 2**total_bits
    powers = 2 ** np.arange(total_bits - 1, -1, -1)

    return bits_a @ powers, bits_b @ powers, q
