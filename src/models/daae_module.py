"""
DAAE: Domain-Adversarial Training of Autoencoder for PLKG.

Adapted from:
  Zhou & Zeng, "Physical-layer secret key generation based on
  domain-adversarial training of autoencoder for spatial correlated
  channels," Applied Intelligence, 53:5304-5319, 2023.

Architecture (Figure 5):
  Shared encoder G_z + Decoder_Bob G_b + Decoder_Eve G_e.

Training (eq 14-16, two-step manual optimization like VPQ):
  Step 1: Update encoder + bob_decoder
    loss = L_bob - lambda * L_eve (Eve decoder parameters frozen)
    Encoder minimizes Bob error and maximizes Eve error.
  Step 2: Update eve_decoder
    loss = L_eve (encoder detached)
    Eve decoder minimizes its own error.

Lambda schedule (eq 25): sigmoid-shaped decay, equal to lambda_0 at epoch 0
and approaching 0 over training (2*lambda_0 is only the epoch -> -inf asymptote).

Reference: Q. Zhou and K. Zeng, Applied Intelligence, vol. 53, pp. 5304-5319, 2023.
"""

import math

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MeanMetric, MinMetric

from src.models.components.encdec import BaseEncDec


class DAAELitModule(LightningModule):
    """DAAE: shared encoder + Bob decoder + Eve decoder."""

    def __init__(
        self,
        encoder: BaseEncDec,
        decoder_bob: BaseEncDec,
        decoder_eve: BaseEncDec,
        lambda_0: float = 2.9,
        delta: float = 3.0,
        total_epochs: int = 500,
        optimizer: torch.optim.Optimizer = None,
        optimizer_eve: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.automatic_optimization = False

        self.encoder = encoder
        self.decoder_bob = decoder_bob
        self.decoder_eve = decoder_eve

        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

    def get_lambda(self):
        """Sigmoid lambda schedule (eq 25).

        Starts high (focus on Eve adversarial), decreases over training
        (shift focus to reciprocity).
        """
        epoch = self.current_epoch
        total = self.hparams.total_epochs
        lam0 = self.hparams.lambda_0
        delta = self.hparams.delta
        return 2 * lam0 * (-1.0 / (1.0 + math.exp(-delta * epoch / total)) + 1.0)

    def training_step(self, batch, batch_idx):
        opt_ab, opt_eve = self.optimizers()
        xa, xb, xe = batch["xa"], batch["xb"], batch["xe"]
        lam = self.get_lambda()

        # --- Step 1: Update encoder + bob_decoder ---
        # Encoder minimizes L_bob and maximizes L_eve
        self.toggle_optimizer(opt_ab)
        opt_ab.zero_grad()

        z = self.encoder(xa)
        xb_hat = self.decoder_bob(z)
        loss_bob = F.mse_loss(xb_hat, xb)

        # Eve reconstruction through the decoder: toggle_optimizer freezes its parameters,
        # so the adversarial gradient reaches only the encoder
        xe_hat = self.decoder_eve(z)
        loss_eve_for_enc = F.mse_loss(xe_hat, xe)

        loss_ab = loss_bob - lam * loss_eve_for_enc
        self.manual_backward(loss_ab)
        opt_ab.step()
        self.untoggle_optimizer(opt_ab)

        # --- Step 2: Update eve_decoder ---
        # Eve decoder minimizes its own reconstruction error
        self.toggle_optimizer(opt_eve)
        opt_eve.zero_grad()

        with torch.no_grad():
            z_detached = self.encoder(xa)
        xe_hat2 = self.decoder_eve(z_detached)
        loss_eve = F.mse_loss(xe_hat2, xe)

        self.manual_backward(loss_eve)
        opt_eve.step()
        self.untoggle_optimizer(opt_eve)

        # Metrics
        with torch.no_grad():
            zb = self.encoder(xb)
            cos_sim = F.cosine_similarity(z.detach(), zb, dim=-1).mean()

        self.log_dict(
            {
                "train/loss": loss_ab,
                "train/loss_bob": loss_bob,
                "train/loss_eve": loss_eve,
                "train/cos_sim": cos_sim,
                "train/lambda": lam,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        xa, xb, xe = batch["xa"], batch["xb"], batch["xe"]
        z = self.encoder(xa)
        xb_hat = self.decoder_bob(z)
        loss_bob = F.mse_loss(xb_hat, xb)

        xe_hat = self.decoder_eve(z)
        loss_eve = F.mse_loss(xe_hat, xe)

        zb = self.encoder(xb)
        cos_sim = F.cosine_similarity(z, zb, dim=-1).mean()

        self.val_loss(loss_bob)
        self.log_dict(
            {
                "val/loss": loss_bob,
                "val/loss_eve": loss_eve,
                "val/cos_sim": cos_sim,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def on_validation_epoch_end(self):
        loss = self.val_loss.compute()
        self.val_loss_best(loss)
        self.log("val/loss_best", self.val_loss_best.compute(), sync_dist=True, prog_bar=True)
        self.val_loss.reset()

    def test_step(self, batch, batch_idx):
        xa, xb, xe = batch["xa"], batch["xb"], batch["xe"]
        z = self.encoder(xa)
        xb_hat = self.decoder_bob(z)
        loss_bob = F.mse_loss(xb_hat, xb)

        xe_hat = self.decoder_eve(z)
        loss_eve = F.mse_loss(xe_hat, xe)

        zb = self.encoder(xb)
        cos_sim = F.cosine_similarity(z, zb, dim=-1).mean()

        self.log_dict(
            {
                "test/loss": loss_bob,
                "test/loss_eve": loss_eve,
                "test/cos_sim": cos_sim,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        params_ab = list(self.encoder.parameters()) + list(self.decoder_bob.parameters())
        opt_ab = self.hparams.optimizer(params=params_ab)
        opt_eve = self.hparams.optimizer_eve(params=self.decoder_eve.parameters())
        if self.hparams.scheduler is not None:
            sched = self.hparams.scheduler(optimizer=opt_ab)
            return [opt_ab, opt_eve], [sched]
        return [opt_ab, opt_eve]
