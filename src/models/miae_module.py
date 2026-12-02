"""
MIAE Baseline: Mutual Information-driven Autoencoder for PLKG.

Adapted from:
  Guo et al., "Physical Layer Secret Key Generation Based on Mutual
  Information-Driven Autoencoder," IEEE TWC 2025.

Architecture:
  - Dual encoders (Alice, Bob) → continuous features z_A, z_B
  - Shared decoder → reconstruct to shared target x̄ = (x_a + x_b) / 2
  - MINE (TNet) → estimate I(z_A; z_B) as lower bound
  - Loss = λ1 * L_MSE + λ2 * L_MI

Reference: D. Guo, J. Xiong, D. Ma, X. Liu, J. Wei, IEEE Trans. Wireless Commun., vol. 24, no. 10, pp. 8042-8056, 2025.
"""

import numpy as np
import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import nn
from torchmetrics import MeanMetric, MinMetric

from src.models.components.encdec import BaseEncDec


class TNet(nn.Module):
    """MINE statistics network (Donsker-Varadhan representation).

    Input: concatenated [z_A; z_B] ∈ R^{2M} → scalar score.
    """

    def __init__(self, feature_dim, hidden_size=512, num_layers=4):
        super().__init__()
        layers = []
        in_dim = 2 * feature_dim
        for i in range(num_layers):
            d_in = in_dim if i == 0 else hidden_size
            layers.extend([nn.Linear(d_in, hidden_size), nn.LeakyReLU(0.3)])
        layers.append(nn.Linear(hidden_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, za, zb):
        return self.net(torch.cat([za, zb], dim=-1)).squeeze(-1)


class MIAELitModule(LightningModule):
    """MIAE: dual encoders + shared decoder + MINE (TNet)."""

    def __init__(
        self,
        encoder_alice: BaseEncDec,
        encoder_bob: BaseEncDec,
        decoder: BaseEncDec,
        tnet_hidden: int = 512,
        tnet_layers: int = 4,
        lambda_z: float = 20.0,
        lambda_1: float = 0.5,
        lambda_2: float = 0.3,
        lambda_I: float = 0.1,
        optimizer: torch.optim.Optimizer = None,
        optimizer_tnet: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.automatic_optimization = False

        self.encoder_alice = encoder_alice
        self.encoder_bob = encoder_bob
        self.decoder = decoder

        feature_dim = encoder_alice.out_dim
        self.tnet = TNet(feature_dim, tnet_hidden, tnet_layers)

        self.val_loss = MeanMetric()
        self.val_loss_best = MinMetric()

    @property
    def feature_dim(self):
        return self.encoder_alice.out_dim

    def compute_mine(self, za, zb):
        """MINE lower bound on I(z_A; z_B) via Donsker-Varadhan."""
        t_joint = self.tnet(za, zb)
        idx = torch.randperm(zb.shape[0], device=zb.device)
        t_marginal = self.tnet(za, zb[idx])
        return t_joint.mean() - torch.logsumexp(t_marginal, dim=0) + np.log(t_marginal.shape[0])

    def _compute_reg(self, za, zb):
        """R_g from eq (17): (log(mean(exp(T(z_A, z̃_B)))))^2."""
        idx = torch.randperm(zb.shape[0], device=zb.device)
        t_marg = self.tnet(za, zb[idx])
        return (torch.logsumexp(t_marg, dim=0) - np.log(len(t_marg))).pow(2)

    def forward(self, batch):
        xa, xb = batch["xa"], batch["xb"]
        za = self.encoder_alice(xa)
        zb = self.encoder_bob(xb)

        x_bar = (xa + xb) / 2
        xa_hat = self.decoder(za)
        xb_hat = self.decoder(zb)

        feature_loss = F.mse_loss(za, zb)
        recon_loss = F.mse_loss(xa_hat, x_bar) + F.mse_loss(xb_hat, x_bar)
        l_mse = self.hparams.lambda_z * feature_loss + recon_loss

        mi_lb = self.compute_mine(za.detach(), zb.detach())
        reg = self._compute_reg(za.detach(), zb.detach())

        return {
            "za": za,
            "zb": zb,
            "l_mse": l_mse,
            "feature_loss": feature_loss,
            "recon_loss": recon_loss,
            "mi_lb": mi_lb,
            "reg": reg,
        }

    def training_step(self, batch, batch_idx):
        opt_ae, opt_tnet = self.optimizers()
        xa, xb = batch["xa"], batch["xb"]
        M = self.feature_dim

        # --- AENet step (Alg.1 lines 4-14) ---
        self.toggle_optimizer(opt_ae)

        za = self.encoder_alice(xa)
        zb = self.encoder_bob(xb)
        x_bar = (xa + xb) / 2
        xa_hat = self.decoder(za)
        xb_hat = self.decoder(zb)

        feature_loss = F.mse_loss(za, zb)
        recon_loss = F.mse_loss(xa_hat, x_bar) + F.mse_loss(xb_hat, x_bar)
        l_mse = self.hparams.lambda_z * feature_loss + recon_loss

        mi_lb = self.compute_mine(za, zb)
        reg = self._compute_reg(za, zb)
        l_mi = (-mi_lb + self.hparams.lambda_I * reg) / M

        # Adaptive gradient clipping (eq 20)
        enc_params = list(self.encoder_alice.parameters()) + list(self.encoder_bob.parameters())

        opt_ae.zero_grad()
        self.manual_backward(self.hparams.lambda_1 * l_mse, retain_graph=True)
        g_e_norm = sum(p.grad.norm().pow(2) for p in enc_params if p.grad is not None).sqrt()
        mse_grads = {id(p): p.grad.clone() for p in enc_params if p.grad is not None}
        dec_grads = {
            id(p): p.grad.clone() for p in self.decoder.parameters() if p.grad is not None
        }

        opt_ae.zero_grad()
        self.manual_backward(self.hparams.lambda_2 * l_mi)
        g_i_norm = sum(p.grad.norm().pow(2) for p in enc_params if p.grad is not None).sqrt()

        clip = min(1.0, (g_e_norm / (g_i_norm + 1e-8)).item())
        for p in enc_params:
            if p.grad is not None:
                p.grad.mul_(clip)
                if id(p) in mse_grads:
                    p.grad.add_(mse_grads[id(p)])

        for p in self.decoder.parameters():
            if id(p) in dec_grads:
                if p.grad is None:
                    p.grad = dec_grads[id(p)]
                else:
                    p.grad.copy_(dec_grads[id(p)])

        opt_ae.step()
        self.untoggle_optimizer(opt_ae)

        l_total = self.hparams.lambda_1 * l_mse + self.hparams.lambda_2 * l_mi

        # --- TNet step (Alg.1 lines 16-23) ---
        self.toggle_optimizer(opt_tnet)
        opt_tnet.zero_grad()

        with torch.no_grad():
            za_d = self.encoder_alice(xa)
            zb_d = self.encoder_bob(xb)

        mi_lb_t = self.compute_mine(za_d, zb_d)
        reg_t = self._compute_reg(za_d, zb_d)
        l_tnet = (-mi_lb_t + self.hparams.lambda_I * reg_t) / M

        self.manual_backward(l_tnet)
        opt_tnet.step()
        self.untoggle_optimizer(opt_tnet)

        with torch.no_grad():
            cos_sim = F.cosine_similarity(za.detach(), zb.detach(), dim=-1).mean()

        self.log_dict(
            {
                "train/loss": l_total,
                "train/recon_loss": recon_loss,
                "train/feature_loss": feature_loss,
                "train/mi_lb": mi_lb,
                "train/cos_sim": cos_sim,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def validation_step(self, batch, batch_idx):
        out = self(batch)
        M = self.feature_dim
        l_mi = (-out["mi_lb"] + self.hparams.lambda_I * out["reg"]) / M
        loss = self.hparams.lambda_1 * out["l_mse"] + self.hparams.lambda_2 * l_mi
        self.val_loss(loss)
        cos_sim = F.cosine_similarity(out["za"], out["zb"], dim=-1).mean()
        self.log_dict(
            {
                "val/loss": loss,
                "val/recon_loss": out["recon_loss"],
                "val/feature_loss": out["feature_loss"],
                "val/mi_lb": out["mi_lb"],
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
        out = self(batch)
        M = self.feature_dim
        l_mi = (-out["mi_lb"] + self.hparams.lambda_I * out["reg"]) / M
        loss = self.hparams.lambda_1 * out["l_mse"] + self.hparams.lambda_2 * l_mi
        cos_sim = F.cosine_similarity(out["za"], out["zb"], dim=-1).mean()
        self.log_dict(
            {
                "test/loss": loss,
                "test/recon_loss": out["recon_loss"],
                "test/feature_loss": out["feature_loss"],
                "test/mi_lb": out["mi_lb"],
                "test/cos_sim": cos_sim,
            },
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

    def configure_optimizers(self):
        ae_params = (
            list(self.encoder_alice.parameters())
            + list(self.encoder_bob.parameters())
            + list(self.decoder.parameters())
        )
        optimizer_ae = self.hparams.optimizer(params=ae_params)
        optimizer_tnet = self.hparams.optimizer_tnet(params=self.tnet.parameters())
        return [optimizer_ae, optimizer_tnet], []
