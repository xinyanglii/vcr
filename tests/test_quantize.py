"""Pins for the CDF-quantize -> Gray-code pipeline (Conv. KG, Zhang2016).

Gray coding happens in exactly one place, `gray_encode_array`; `cdf_quantize`
returns raw np.digitize level indices. Composing the two yields a Gray code,
whose defining property is that adjacent quantization cells differ in exactly
one bit, which caps the bit error rate at one bit per symbol disagreement
between Alice and Bob.

Applying the Gray map twice breaks this property at ql >= 2 (g(g(.)) on 2-bit
values is natural binary, so cells 1|2 differ in two bits) and is the identity
at ql = 1. The tests pin the adjacency property at ql = 2, 3 and the
byte-identity of the ql = 1 pipeline against the double-coded composition.
"""

import numpy as np

from src.utils.quantize import (
    cdf_quantize,
    features_to_composite_symbols,
    gray_encode,
    gray_encode_array,
)


def test_adjacent_cells_differ_in_one_bit():
    """Quantize a smooth ramp: every cell boundary flips exactly one bit."""
    for ql in (2, 3):
        x = np.linspace(0.0, 1.0, 1024)
        symbols, _, _ = cdf_quantize(x, ql)
        bits = gray_encode_array(symbols, ql)
        boundaries = np.flatnonzero(symbols[:-1] != symbols[1:])
        assert len(boundaries) == 2**ql - 1  # the ramp crosses each threshold once
        for i in boundaries:
            assert np.sum(bits[i] != bits[i + 1]) == 1, (ql, i, bits[i], bits[i + 1])


def test_ql1_byte_identical_to_double_coded_composition():
    """At ql = 1 the double-coded composition (Gray at quantization time and
    again in `gray_encode_array`) equals the single-coded pipeline bit for
    bit — the identity that keeps every published Conv. KG number valid."""
    rng = np.random.default_rng(1)
    xa = rng.normal(size=4096)
    xb = xa + 0.3 * rng.normal(size=4096)
    ql = 1

    for alpha in (0.0, 0.2):
        # double-coded reference, inlined
        thresholds_ref = np.quantile(xa, np.linspace(0, 1, 2**ql + 1)[1:-1])
        sym_a_ref = np.vectorize(gray_encode)(np.digitize(xa, thresholds_ref))
        sym_b_ref = np.vectorize(gray_encode)(np.digitize(xb, thresholds_ref))
        valid_ref = np.ones(len(xa), dtype=bool)
        if alpha > 0:
            for t in thresholds_ref:
                valid_ref &= np.abs(xa - t) > alpha * np.std(xa)

        sym_a, valid, thresholds = cdf_quantize(xa, ql, alpha=alpha)
        sym_b = np.digitize(xb, thresholds)

        assert thresholds.tobytes() == thresholds_ref.tobytes()
        assert sym_a.tobytes() == sym_a_ref.tobytes()
        assert sym_b.tobytes() == sym_b_ref.tobytes()
        assert np.array_equal(valid, valid_ref)
        # final composite key bits
        assert np.array_equal(gray_encode_array(sym_a, ql), gray_encode_array(sym_a_ref, ql))
        assert np.array_equal(gray_encode_array(sym_b, ql), gray_encode_array(sym_b_ref, ql))


def test_gray_encode_array_known_values():
    assert gray_encode(3) == 2
    bits2 = gray_encode_array(np.array([0, 1, 2, 3]), 2)
    assert np.array_equal(bits2, [[0, 0], [0, 1], [1, 1], [1, 0]])
    # gray: 3 -> 2, 4 -> 6, 5 -> 7, 7 -> 4 (MSB first)
    bits3 = gray_encode_array(np.array([3, 4, 5, 7]), 3)
    assert np.array_equal(bits3, [[0, 1, 0], [1, 1, 0], [1, 1, 1], [1, 0, 0]])


def test_features_to_composite_symbols_b1():
    """b = 1: one median-threshold bit per dimension, dimension 0 is the MSB;
    identical inputs round-trip to identical near-uniform symbols."""
    za = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    w, v, q = features_to_composite_symbols(za, za.copy(), b=1)
    assert q == 4
    assert np.array_equal(w, [0, 1, 2, 3])
    assert np.array_equal(w, v)

    rng = np.random.default_rng(2)
    za = rng.normal(size=(4096, 3))
    w, v, q = features_to_composite_symbols(za, za, b=1)
    assert q == 8
    assert np.array_equal(w, v)
    counts = np.bincount(w, minlength=q)
    assert counts.min() > 0.8 * counts.mean()  # equal-probability quantiles
