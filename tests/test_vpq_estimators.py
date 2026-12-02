"""Forward-pass checks for the VPQ variational leakage estimators.

``mi_vlb`` and ``mi_vub`` are built from a repeat/reshape pairing of the
posterior p_theta(w|x_i) with the predictor logits over z_j; this file compares
them against an explicit two-nested-loop evaluation of

    E[i, j] = sum_w p_theta(w | x_i) log p_psi(w | z_j),
    mi_vlb  = mean_i E[i, i],
    mi_vub  = mi_vlb - mean_{i, j} E[i, j],

so a mispaired repeat/reshape shows up as a wrong diagonal.
"""

import pytest
import torch
import torch.nn.functional as F

from src.models.components.encdec import MLPEncDec
from src.models.vpq_module import VariationalProbabilisticQuantizationLitModule

WDIM = 4
IN_DIM = 6
BATCH = 8


def _make_module(**overrides):
    def enc():
        return MLPEncDec((1, IN_DIM), WDIM, num_layers=2, hidden_size=16, dropout=0.0)

    kwargs = dict(
        encoder_alice=enc(),
        encoder_bob=enc(),
        encoder_eve=enc(),
        share_encoder=False,
        optimizer=None,
        optimizer_eve=None,
        scheduler=None,
        scheduler_eve=None,
        acc_weight=1.0,
        leak_weight=1.0,
        adaptive_leak_weight=False,
        leak_weight_max=10.0,
        train_eve_per_steps=1,
        after_steps_no_ab=-1,
    )
    kwargs.update(overrides)
    return VariationalProbabilisticQuantizationLitModule(**kwargs)


def _batch():
    return {
        "xa": torch.randn(BATCH, IN_DIM),
        "xb": torch.randn(BATCH, IN_DIM),
        "xe": torch.randn(BATCH, IN_DIM),
    }


def test_mi_bounds_match_nested_loop_reference():
    torch.manual_seed(0)
    module = _make_module().eval()
    batch = _batch()
    with torch.no_grad():
        out = module(batch)
        p_alice = module.encoder_alice(batch["xa"]).softmax(dim=-1).double()
        log_q = F.log_softmax(module.encoder_eve(batch["xe"]).double(), dim=-1)

    E = torch.empty(BATCH, BATCH, dtype=torch.float64)
    for i in range(BATCH):
        for j in range(BATCH):
            E[i, j] = (p_alice[i] * log_q[j]).sum()
    mi_vlb_ref = E.diag().mean()
    mi_vub_ref = mi_vlb_ref - E.mean()

    assert abs(out["mi_vlb"].item() - mi_vlb_ref.item()) < 1e-6
    assert abs(out["mi_vub"].item() - mi_vub_ref.item()) < 1e-6


def test_forward_requires_xe():
    torch.manual_seed(0)
    module = _make_module().eval()
    batch = _batch()
    del batch["xe"]
    with pytest.raises(ValueError, match="xe"):
        module(batch)


def test_training_step_rejects_step_with_no_branch():
    """Past the AB freeze a non-Eve step computes no loss and must fail fast."""
    torch.manual_seed(0)
    module = _make_module(after_steps_no_ab=0, train_eve_per_steps=2)
    module.num_training_steps = 1  # odd: AB frozen and Eve skips
    with pytest.raises(RuntimeError, match="no loss"):
        module.training_step(_batch(), 0)
