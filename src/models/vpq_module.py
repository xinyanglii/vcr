"""Variational Probabilistic Quantization (VPQ) for secret key generation.

Two-stage framework:
  Stage 1 (this module): Encoders map channel observations (x_A, x_B) to
    discrete key symbols (W, V) via soft probabilistic quantization, trained
    with entropy maximization, agreement, and leakage minimization losses.
  Stage 2 (key_reconcile.py): Reed-Solomon code-offset reconciliation.

Training uses manual optimization with two optimizer groups:
  - Alice/Bob encoders: maximize H(W), Pr{W=V}, minimize I_VUB(W;Z)
  - Eve encoder: maximize I_VLB(W;Z) (adversarial)

Reference: "Variational Secret Common Randomness Extraction", IEEE TWC.
"""

from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch.autograd import grad
from torchmetrics import MeanMetric, MinMetric

from src.models.components.encdec import BaseEncDec


class VariationalProbabilisticQuantizationLitModule(LightningModule):
    """VPQ Lightning module with adversarial training against Eve.

    Each encoder maps observations to logits over ``|W|`` symbols. The softmax
    output p(w|x) defines a probabilistic quantizer. Keys are sampled as
    W ~ Categorical(p_alice), V ~ Categorical(p_bob).

    Loss = -(H(W) + H(V))/2 - acc_weight * Pr{W=V} + leak_weight * I_VUB(W;Z)
    """

    def __init__(
        self,
        encoder_alice: BaseEncDec,
        encoder_bob: BaseEncDec,
        encoder_eve: BaseEncDec,
        share_encoder: bool,
        optimizer: torch.optim.Optimizer,
        optimizer_eve: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        scheduler_eve: torch.optim.lr_scheduler,
        acc_weight: float,
        leak_weight: float,
        adaptive_leak_weight: bool,
        leak_weight_max: float,
        train_eve_per_steps: int,
        after_steps_no_ab: int,
        ema_factor: float = 0.9,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        assert (
            encoder_alice.out_dim == encoder_bob.out_dim == encoder_eve.out_dim
        ), "Encoders must have the same output size"

        self.encoder_alice = encoder_alice
        self.encoder_bob = encoder_bob if not share_encoder else encoder_alice
        self.encoder_eve = encoder_eve

        self.automatic_optimization = False

        self.lam = 0.0
        self.num_training_steps = 0
        self.ema_factor = ema_factor

        self.wdim = encoder_alice.out_dim
        self.went_max = np.log(self.wdim)

        self.register_buffer("Pab_prev", torch.ones((self.wdim, self.wdim)) / self.wdim**2)
        self.validation_step_outputs = []
        self.test_step_outputs = []

        self.val_acc = MeanMetric()
        self.val_mi_vub = MeanMetric()

        self.test_acc = MeanMetric()
        self.test_mi_vub = MeanMetric()

        self.val_loss_best = MinMetric()

    def forward(
        self, batch: dict[str, torch.Tensor], use_ema: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass: encode observations, compute agreement and leakage bounds.

        Returns dict with p_alice, p_bob, p_eve, Pab (joint), acc (Pr{W=V}),
        mi_vlb (I_VLB(W;Z)), mi_vub (I_VUB(W;Z)).
        """
        xa = batch["xa"]
        xb = batch["xb"]
        xe = batch.get("xe")
        if xe is None:
            raise ValueError("batch has no 'xe'; the leakage bounds need Eve's observation")

        logits_alice = self.encoder_alice(xa)
        logits_bob = self.encoder_bob(xb)
        logits_eve = self.encoder_eve(xe)

        p_alice = logits_alice.softmax(dim=-1).flatten(0, -2)
        p_bob = logits_bob.softmax(dim=-1).flatten(0, -2)
        p_eve = logits_eve.softmax(dim=-1).flatten(0, -2)

        # Soft agreement: Pr{W=V} = E[sum_w p_alice(w) * p_bob(w)]
        inner_product = (p_alice * p_bob).sum(dim=-1)
        acc = inner_product.mean()

        # Empirical joint P(W,V) for entropy computation
        Pab = (p_alice.unsqueeze(-1) * p_bob.unsqueeze(-2)).mean(dim=0)
        if self._trainer and self.trainer.world_size > 1:
            # Aggregate Pab across GPUs for accurate joint estimate
            Pab = self.all_gather(Pab, sync_grads=True).mean(dim=0)

        if use_ema:
            Pab = self.Pab_prev * self.ema_factor + Pab * (1 - self.ema_factor)
            self.Pab_prev = Pab.detach()
            self.Pab_prev = self.Pab_prev / self.Pab_prev.sum()

        Pab = Pab / Pab.sum()

        # Variational leakage bounds (computed on local batch, not all_gathered)
        # I_VLB = E_{p(w,z)}[log p_psi(w|z)]
        # I_VUB = I_VLB - E_{p(w)p(z)}[log p_psi(w|z)]
        batch_size = p_alice.shape[0]

        p_alice_margin_extend = (
            p_alice.unsqueeze(0).repeat(batch_size, 1, 1).reshape(-1, self.wdim)
        )
        logits_eve_margin_extend = (
            logits_eve.unsqueeze(1).repeat(1, batch_size, 1).reshape(-1, self.wdim)
        )

        leak_mat = -F.cross_entropy(
            logits_eve_margin_extend, p_alice_margin_extend, reduction="none"
        )
        leak_mat = leak_mat.reshape(batch_size, batch_size)

        mi_vlb = leak_mat.diag().mean()  # E_{p(w,z)}[log p_psi(w|z)]
        leak_neg = leak_mat.mean()  # E_{p(w)p(z)}[log p_psi(w|z)]

        mi_vub = mi_vlb - leak_neg

        out = {}
        out["p_alice"] = p_alice
        out["p_bob"] = p_bob
        out["p_eve"] = p_eve
        out["Pab"] = Pab

        out["acc"] = acc

        out["mi_vlb"] = mi_vlb
        out["mi_vub"] = mi_vub

        return out

    def compute_entropy(self, Pab: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute H(W), H(V), H(W|V) from empirical joint P(W,V) in nats."""
        eps = torch.finfo(Pab.dtype).eps
        Pab = Pab.clamp(min=eps)
        Pab = Pab / Pab.sum()
        pa = Pab.sum(dim=-1, keepdim=True)
        pb = Pab.sum(dim=-2, keepdim=True)

        Ha = -torch.xlogy(Pab, pa).sum()
        Hb = -torch.xlogy(Pab, pb).sum()
        Ha_b = -torch.xlogy(Pab, Pab / pb).sum()

        out = {}
        out["Ha"] = Ha
        out["Hb"] = Hb
        out["Ha_b"] = Ha_b

        return out

    def compute_loss_ab(self, entropy_out: dict[str, torch.Tensor], acc, mi_vub) -> torch.Tensor:
        """Compute Alice/Bob loss: -(H(W)+H(V))/2 - aw*acc + lw*lambda*I_VUB."""
        Ha = entropy_out["Ha"]
        Hb = entropy_out["Hb"]
        Ha_b = entropy_out["Ha_b"]

        mi_ab = Ha - Ha_b
        # Entropy maximization + agreement, scaled by EMA bias correction
        loss_ab = -(Ha + Hb) / 2 / (1 - self.ema_factor) - acc * self.hparams.acc_weight

        # Adaptive leak weight: match gradient norms of loss_ab and mi_vub
        if loss_ab.requires_grad and mi_vub.requires_grad:
            self.update_leak_weight(loss_ab, mi_vub)
        loss = loss_ab + self.hparams.leak_weight * self.lam * mi_vub

        out = {}

        out["mi_ab"] = mi_ab
        out["loss"] = loss

        return out

    def update_leak_weight(self, L1, L2):
        if self.hparams.leak_weight <= 0:
            self.lam = 0.0
            return
        if not self.hparams.adaptive_leak_weight:
            self.lam = 1.0
            return
        if self.hparams.share_encoder:
            params = list(self.encoder_alice.linear_out.parameters())
        else:
            params = list(self.encoder_alice.linear_out.parameters()) + list(
                self.encoder_bob.linear_out.parameters()
            )
        if all(p.requires_grad for p in params):
            gradL1 = grad(L1, params, retain_graph=True, allow_unused=True)[0].norm(2)
            gradL2 = grad(L2, params, retain_graph=True, allow_unused=True)[0].norm(2)
            with torch.no_grad():
                lam = gradL1 / (gradL2 + 1e-7)
                self.lam = lam.clamp(0.0, self.hparams.leak_weight_max)

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """One manual-optimization step: an Alice/Bob update (unless frozen by
        `after_steps_no_ab`), then an Eve update on its scheduled steps.

        :param batch: A batch dict with observation tensors "xa", "xb", "xe".
        :param batch_idx: The index of the current batch.
        """
        train_ab = (
            self.hparams.after_steps_no_ab < 0
            or self.num_training_steps < self.hparams.after_steps_no_ab
        )
        train_eve = (
            self.hparams.train_eve_per_steps > 0
            and self.num_training_steps % self.hparams.train_eve_per_steps == 0
        )
        if not (train_ab or train_eve):
            # The log_dict below needs losses from at least one branch; running
            # past the AB freeze is only well-defined with train_eve_per_steps=1.
            raise RuntimeError(
                f"step {self.num_training_steps}: AB updates are frozen "
                f"(after_steps_no_ab={self.hparams.after_steps_no_ab}) and this is not "
                f"an Eve step (train_eve_per_steps={self.hparams.train_eve_per_steps}), "
                f"so no loss is computed"
            )

        opt_ab, opt_eve = self.optimizers()
        schedulers = self.lr_schedulers()

        if train_ab:
            self.toggle_optimizer(opt_ab)
            opt_ab.zero_grad()
            out = self(batch, use_ema=True)
            entropy_out = self.compute_entropy(out["Pab"])
            loss_ab_out = self.compute_loss_ab(entropy_out, out["acc"], out["mi_vub"])
            self.manual_backward(loss_ab_out["loss"])
            opt_ab.step()
            self.untoggle_optimizer(opt_ab)

        if train_eve:
            # entropy_out / loss_ab_out feed the log_dict below — on frozen-AB
            # steps this branch is their only source.
            self.toggle_optimizer(opt_eve)
            opt_eve.zero_grad()
            out = self(batch, use_ema=True)
            entropy_out = self.compute_entropy(out["Pab"])
            loss_ab_out = self.compute_loss_ab(entropy_out, out["acc"], out["mi_vub"])
            self.manual_backward(-out["mi_vlb"])
            opt_eve.step()
            self.untoggle_optimizer(opt_eve)

        if schedulers:
            if isinstance(schedulers, list):
                for sch in schedulers:
                    sch.step()
            else:
                schedulers.step()

        self.num_training_steps += 1

        self.log_dict(
            {
                "train/loss": loss_ab_out["loss"],
                "train/Ha": entropy_out["Ha"] / np.log(2),
                "train/acc": out["acc"],
                "train/mi_vlb": out["mi_vlb"] / np.log(2),
                "train/mi_vub": out["mi_vub"] / np.log(2),
                "train/Ha_b": entropy_out["Ha_b"] / np.log(2),
                "train/mi_ab": loss_ab_out["mi_ab"] / np.log(2),
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        self.log_dict(
            {
                "leak_weight": self.lam,
            },
            on_step=True,
            sync_dist=True,
        )

    def validation_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step.

        :param batch: A batch dict with observation tensors "xa", "xb", "xe".
        :param batch_idx: The index of the current batch.
        """
        out = self(batch, use_ema=False)
        self.validation_step_outputs.append(out["Pab"])
        self.val_acc(out["acc"])
        self.val_mi_vub(out["mi_vub"])

        self.log_dict(
            {
                "val/acc": out["acc"],
                "val/mi_vlb": out["mi_vlb"] / np.log(2),
                "val/mi_vub": out["mi_vub"] / np.log(2),
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_validation_epoch_end(self) -> None:
        "Lightning hook that is called when a validation epoch ends."
        Pab = torch.stack(self.validation_step_outputs).mean(dim=0)
        self.validation_step_outputs.clear()
        entropy_out = self.compute_entropy(Pab)
        out = self.compute_loss_ab(
            entropy_out,
            self.val_acc.compute(),
            self.val_mi_vub.compute(),
        )

        self.val_acc.reset()
        self.val_mi_vub.reset()

        loss = out["loss"]
        self.val_loss_best(loss)
        # log val_loss_best as a value through `.compute()`, not as the metric
        # object — lightning would reset the object after each epoch
        self.log_dict(
            {
                "val/Ha": entropy_out["Ha"] / np.log(2),
                "val/mi_ab": out["mi_ab"] / np.log(2),
                "val/Ha_b": entropy_out["Ha_b"] / np.log(2),
                "val/loss": loss,
                "val/loss_best": self.val_loss_best.compute(),
            },
            sync_dist=True,
            prog_bar=True,
        )

    def test_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step.

        :param batch: A batch dict with observation tensors "xa", "xb", "xe".
        :param batch_idx: The index of the current batch.
        """
        out = self(batch, use_ema=False)
        self.test_step_outputs.append(out["Pab"])

        # update and log metrics
        self.test_acc(out["acc"])
        self.test_mi_vub(out["mi_vub"])
        self.log_dict(
            {
                "test/acc": out["acc"],
                "test/mi_vlb": out["mi_vlb"] / np.log(2),
                "test/mi_vub": out["mi_vub"] / np.log(2),
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_test_epoch_end(self):
        """Lightning hook that is called when a test epoch ends."""
        Pab = torch.stack(self.test_step_outputs).mean(dim=0)
        self.test_step_outputs.clear()
        entropy_out = self.compute_entropy(Pab)
        out = self.compute_loss_ab(
            entropy_out,
            self.test_acc.compute(),
            self.test_mi_vub.compute(),
        )

        self.test_acc.reset()
        self.test_mi_vub.reset()

        loss = out["loss"]
        self.log_dict(
            {
                "test/Ha": entropy_out["Ha"] / np.log(2),
                "test/loss": loss,
                "test/mi_ab": out["mi_ab"] / np.log(2),
                "test/Ha_b": entropy_out["Ha_b"] / np.log(2),
            },
            sync_dist=True,
            prog_bar=True,
        )

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure the two optimizer groups: the Alice/Bob encoders (a single
        encoder's parameters when `share_encoder`, otherwise Alice's followed by
        Bob's) and the Eve encoder, each with its optional scheduler.

        :return: A tuple (optimizer list, scheduler list).
        """
        if self.hparams.share_encoder:
            encoder_params = list(self.encoder_alice.parameters())
        else:
            encoder_params = list(self.encoder_alice.parameters()) + list(
                self.encoder_bob.parameters()
            )

        params = encoder_params
        optimizer = self.hparams.optimizer(params=params)
        optimizer_eve = self.hparams.optimizer_eve(params=list(self.encoder_eve.parameters()))
        optimizer_list = [optimizer, optimizer_eve]
        scheduler_list = []
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            scheduler_list.append(scheduler)
        if self.hparams.scheduler_eve is not None:
            scheduler_eve = self.hparams.scheduler_eve(optimizer=optimizer_eve)
            scheduler_list.append(scheduler_eve)
        return optimizer_list, scheduler_list
