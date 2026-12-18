"""Frozen 1D SIGReg-JEPA encoder, nominal predictor P_0, and glucose readout head for simglucose."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


def normalize_obs_seq(obs: Tensor) -> Tensor:
    """Scale observable stream (..., 3) = [CGM mg/dL, insulin U/min, meal g/min] smoothly."""
    cgm = (obs[..., 0] - 140.0) / 50.0
    ins = torch.log1p(obs[..., 1].clamp(min=0.0) / 0.05) / 2.5
    meal = obs[..., 2].clamp(min=0.0) / 2.0
    return torch.stack([cgm, ins, meal], dim=-1)


def normalize_action_pair(act: Tensor) -> Tensor:
    """Scale action+meal control vector (..., 2) = [insulin U/min, meal g/min]."""
    ins = torch.log1p(act[..., 0].clamp(min=0.0) / 0.05) / 2.5
    meal = act[..., 1].clamp(min=0.0) / 2.0
    return torch.stack([ins, meal], dim=-1)


def sigreg_loss(z: Tensor, n_slices: int = 64, n_knots: int = 13) -> Tensor:
    """Sketched Isotropic Gaussian Regularizer (Balestriero & LeCun, LeJEPA Epps-Pulley test)."""
    z_flat = z.reshape(-1, z.shape[-1])
    if z_flat.shape[0] < 4:
        return torch.zeros((), device=z.device, dtype=z.dtype)
    dirs = torch.randn(z_flat.shape[-1], n_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp(min=1e-8)
    proj = z_flat @ dirs  # (N, K)
    t_knots = torch.linspace(-3.5, 3.5, n_knots, device=z.device, dtype=z.dtype).view(1, 1, n_knots)
    angles = proj.unsqueeze(-1) * t_knots  # (N, K, M)
    ecf_real = angles.cos().mean(dim=0)  # (K, M)
    ecf_imag = angles.sin().mean(dim=0)  # (K, M)
    target_real = torch.exp(-0.5 * t_knots.squeeze(0).pow(2))  # (1, M)
    weights = torch.exp(-0.5 * t_knots.squeeze(0).pow(2))
    err_sq = ((ecf_real - target_real).pow(2) + ecf_imag.pow(2)) * weights
    return 10.0 * err_sq.mean()


class SIGRegJEPAEncoder(nn.Module):
    """Lightweight 1D temporal encoder mapping L=12 history steps of (CGM, ins, meal) -> z in R^{32}."""

    def __init__(self, in_channels: int = 3, window_len: int = 12, z_dim: int = 32) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.window_len = window_len
        self.z_dim = z_dim
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 48, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 48, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(48 * 2 + in_channels, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Linear(96, z_dim),
        )

    def forward(self, win_raw: Tensor) -> Tensor:
        """Encode (B, L, 3) raw observable window into R^{z_dim}."""
        x = normalize_obs_seq(win_raw)
        h = self.conv(x.transpose(1, 2))  # (B, 48, L)
        h_last = h[:, :, -1]
        h_mean = h.mean(dim=-1)
        x_last = x[:, -1]
        return self.proj(torch.cat([h_last, h_mean, x_last], dim=-1))


class ActionEncoderT1D(nn.Module):
    """Map normalized (insulin, announced_meal) action pair -> z_dim embedding."""

    def __init__(self, action_dim: int = 2, z_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, z_dim),
        )

    def forward(self, act_raw: Tensor) -> Tensor:
        return self.net(normalize_action_pair(act_raw))


class NominalT1DPredictor(nn.Module):
    """3-frame history latent predictor P_0(z_{t-2:t}, a_emb_{t-2:t}) -> z_{t+1}."""

    def __init__(self, z_dim: int = 32, hidden_dim: int = 128, history_size: int = 3) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.history_size = history_size
        in_dim = history_size * (2 * z_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, z_dim),
        )

    def forward(self, z_hist: Tensor, act_emb_hist: Tensor, cond_add: Tensor | None = None) -> Tensor:
        """Predict next z (B, z_dim) given padded/unpadded (B, T<=3, z_dim) histories."""
        bsz, t_cur, d = z_hist.shape
        hs = self.history_size
        if cond_add is not None:
            act_emb_hist = act_emb_hist + cond_add.unsqueeze(1)
        if t_cur < hs:
            pad_n = hs - t_cur
            z_pad = z_hist[:, :1].expand(bsz, pad_n, d)
            a_pad = act_emb_hist[:, :1].expand(bsz, pad_n, d)
            z_h = torch.cat([z_pad, z_hist], dim=1)
            a_h = torch.cat([a_pad, act_emb_hist], dim=1)
        else:
            z_h = z_hist[:, -hs:]
            a_h = act_emb_hist[:, -hs:]
        feat = torch.cat([z_h, a_h], dim=-1).reshape(bsz, hs * 2 * d)
        return z_h[:, -1] + self.net(feat)


class GlucoseReadoutHead(nn.Module):
    """Frozen glucose readout head g_hat(z_t) -> blood glucose in mg/dL."""

    def __init__(self, z_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, z: Tensor) -> Tensor:
        return 140.0 + 50.0 * self.net(z).squeeze(-1)


class FrozenT1DJEPAWrapper(nn.Module):
    """Permanently frozen E, P_0, and glucose readout g_hat with diagonal latent stats (secondary only)."""

    def __init__(
        self,
        encoder: SIGRegJEPAEncoder,
        action_encoder: ActionEncoderT1D,
        predictor: NominalT1DPredictor,
        readout: GlucoseReadoutHead,
        diag_mean: Tensor | None = None,
        diag_std: Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder.eval()
        self.action_encoder = action_encoder.eval()
        self.predictor = predictor.eval()
        self.readout = readout.eval()
        for p in self.parameters():
            p.requires_grad_(False)
        z_dim = encoder.z_dim
        self.register_buffer("diag_mean", torch.zeros(z_dim) if diag_mean is None else diag_mean.detach().clone())
        self.register_buffer("diag_std", torch.ones(z_dim) if diag_std is None else diag_std.detach().clone())

    @property
    def embed_dim(self) -> int:
        return self.encoder.z_dim

    @property
    def history_size(self) -> int:
        return self.predictor.history_size

    @property
    def window_len(self) -> int:
        return self.encoder.window_len

    @torch.no_grad()
    def encode_window(self, win_raw: Tensor) -> Tensor:
        return self.encoder(win_raw)

    @torch.no_grad()
    def encode_action(self, act_raw: Tensor) -> Tensor:
        return self.action_encoder(act_raw)

    @torch.no_grad()
    def predict_next_raw(
        self,
        z_hist: Tensor,
        act_emb_hist: Tensor,
        cond_add: Tensor | None = None,
    ) -> Tensor:
        return self.predictor(z_hist, act_emb_hist, cond_add=cond_add)

    def decode_glucose(self, z: Tensor) -> Tensor:
        return self.readout(z)

    def standardize_diag(self, z: Tensor) -> Tensor:
        return (z - self.diag_mean) / self.diag_std.clamp(min=1e-3)


def extract_sliding_windows(obs_seq: Tensor, window_len: int = 12) -> Tensor:
    """Build causal L=12 observable windows (N, T, L, 3) padding prefix cleanly by obs_seq[:, :1]."""
    bsz, t_all, ch = obs_seq.shape
    pad = obs_seq[:, :1].expand(bsz, window_len - 1, ch)
    padded = torch.cat([pad, obs_seq], dim=1)
    # Unfold along time axis -> (B, t_all, ch, window_len) -> transpose last 2 dims
    wins = padded.unfold(dimension=1, size=window_len, step=1).permute(0, 1, 3, 2)
    return wins


def fit_frozen_sigreg_jepa(
    train_obs: np.ndarray,
    train_act: np.ndarray,
    val_obs: np.ndarray,
    *,
    nominal_adult_obs: np.ndarray | None = None,
    nominal_adult_act: np.ndarray | None = None,
    val_act: np.ndarray | None = None,
    z_dim: int = 32,
    window_len: int = 12,
    epochs: int = 50,
    batches_per_epoch: int = 20,
    rollout_steps: int = 6,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 0,
) -> tuple[FrozenT1DJEPAWrapper, dict[str, float]]:
    """Train LeJEPA (L_pred + lambda * SIGReg) + glucose readout strictly on train-patient data, then freeze."""
    torch.manual_seed(seed)
    enc = SIGRegJEPAEncoder(in_channels=3, window_len=window_len, z_dim=z_dim)
    aenc = ActionEncoderT1D(action_dim=2, z_dim=z_dim)
    pred = NominalT1DPredictor(z_dim=z_dim, hidden_dim=128, history_size=3)

    tr_obs_t = torch.as_tensor(train_obs, dtype=torch.float32)  # (N, T, 3)
    tr_act_t = torch.as_tensor(train_act, dtype=torch.float32)  # (N, T-1, 2)
    tr_wins = extract_sliding_windows(tr_obs_t, window_len=window_len)  # (N, T, L, 3)

    opt = torch.optim.AdamW(
        list(enc.parameters()) + list(aenc.parameters()) + list(pred.parameters()),
        lr=lr,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    n_eps, t_steps = tr_act_t.shape[0], tr_act_t.shape[1]
    rng = np.random.default_rng(seed)

    eff_roll = min(rollout_steps, max(1, t_steps - 2))
    hi_start = max(1, t_steps - eff_roll + 1)
    lo_start = min(2, hi_start - 1)
    # Build per-(ep, t) index pairs, identifying meal/bolus windows for 50% biased sampling
    all_t = np.arange(lo_start, hi_start) if hi_start > lo_start else np.array([0])
    all_pairs_ep = np.repeat(np.arange(n_eps), len(all_t))
    all_pairs_t = np.tile(all_t, n_eps)
    active_mask = (train_act[:, all_t, 1] > 0.2) | (train_act[:, all_t, 0] > 0.08)
    act_ep, act_t_idx = np.where(active_mask)
    active_pairs_ep = act_ep
    active_pairs_t = all_t[act_t_idx] if len(act_t_idx) > 0 else all_pairs_t
    if len(act_t_idx) == 0:
        active_pairs_ep = all_pairs_ep

    def _sample_ep_t(bsz: int) -> tuple[Tensor, Tensor]:
        n_act = bsz // 2 if len(active_pairs_ep) > 0 else 0
        n_uni = bsz - n_act
        sel_u = rng.integers(0, len(all_pairs_ep), size=n_uni)
        ep_u, t_u = all_pairs_ep[sel_u], all_pairs_t[sel_u]
        if n_act > 0:
            sel_a = rng.integers(0, len(active_pairs_ep), size=n_act)
            ep_idx = np.concatenate([ep_u, active_pairs_ep[sel_a]])
            t_idx = np.concatenate([t_u, active_pairs_t[sel_a]])
        else:
            ep_idx, t_idx = ep_u, t_u
        return torch.as_tensor(ep_idx, dtype=torch.long), torch.as_tensor(t_idx, dtype=torch.long)

    def _slice_per_item_batch(
        wins_all: Tensor, act_all: Tensor, ep_idx: Tensor, t_idx: Tensor, r_steps: int
    ) -> tuple[Tensor, Tensor]:
        # Extract context [t-2 .. t+r_steps] (len = 3 + r_steps) per item independently
        bsz = ep_idx.shape[0]
        offsets_z = torch.arange(-2, r_steps + 1, dtype=torch.long).unsqueeze(0)  # (1, 3 + r_steps)
        t_mat_z = (t_idx.unsqueeze(1) + offsets_z).clamp(min=0, max=wins_all.shape[1] - 1)
        sub_wins = wins_all[ep_idx.unsqueeze(1), t_mat_z]  # (B, 3 + r_steps, L, 3)

        offsets_a = torch.arange(-2, r_steps, dtype=torch.long).unsqueeze(0)  # (1, 2 + r_steps)
        t_mat_a = (t_idx.unsqueeze(1) + offsets_a).clamp(min=0, max=act_all.shape[1] - 1)
        sub_act = act_all[ep_idx.unsqueeze(1), t_mat_a]  # (B, 2 + r_steps, 2)
        return sub_wins, sub_act

    for _ in range(epochs):
        for _b in range(batches_per_epoch):
            ep_idx, t_idx = _sample_ep_t(batch_size)
            bsz = ep_idx.shape[0]
            sub_wins, sub_act = _slice_per_item_batch(tr_wins, tr_act_t, ep_idx, t_idx, eff_roll)
            z_sub = enc(sub_wins.reshape(-1, window_len, 3)).reshape(bsz, 3 + eff_roll, z_dim)
            a_sub = aenc(sub_act.reshape(-1, 2)).reshape(bsz, 2 + eff_roll, z_dim)

            # Frame index 2 is time t (frames 0,1,2 are t-2, t-1, t); future frames are 3..2+eff_roll
            z_buf = [z_sub[:, 0], z_sub[:, 1], z_sub[:, 2]]
            step1_pred = pred(torch.stack(z_buf, dim=1), a_sub[:, 0:3])
            l_1step = F.mse_loss(step1_pred, z_sub[:, 3].detach())

            pred_losses = []
            for k in range(eff_roll):
                z_h = torch.stack(z_buf[-3:], dim=1)
                a_h = a_sub[:, k : k + 3]
                z_next = pred(z_h, a_h)
                pred_losses.append(F.mse_loss(z_next, z_sub[:, 3 + k].detach()))
                z_buf.append(z_next)
            l_rollout = torch.stack(pred_losses).mean()
            l_sig = sigreg_loss(z_sub, n_slices=64)
            loss = l_1step + l_rollout + 1.5 * l_sig
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(aenc.parameters()) + list(pred.parameters()), 1.0
            )
            opt.step()
        sched.step()

    enc.eval()
    aenc.eval()
    for p in list(enc.parameters()) + list(aenc.parameters()):
        p.requires_grad_(False)

    # Encode all frozen train latents to fit GlucoseReadoutHead and diag stats
    with torch.no_grad():
        flat_z = enc(tr_wins.reshape(-1, window_len, 3))
        flat_y = tr_obs_t[..., 0].reshape(-1)
        diag_mean = flat_z.mean(dim=0)
        diag_std = flat_z.std(dim=0, unbiased=False).clamp(min=1e-2)

    readout = GlucoseReadoutHead(z_dim=z_dim)
    r_opt = torch.optim.AdamW(readout.parameters(), lr=3e-3, weight_decay=1e-4)
    n_pts = flat_z.shape[0]
    for _ in range(25):
        perm = torch.randperm(n_pts)
        for s in range(0, n_pts, 512):
            idx = perm[s : s + 512]
            loss_r = F.mse_loss(readout(flat_z[idx]), flat_y[idx])
            r_opt.zero_grad(set_to_none=True)
            loss_r.backward()
            r_opt.step()
    readout.eval()
    for p in readout.parameters():
        p.requires_grad_(False)

    # Optional nominal-adult predictor calibration strictly on frozen (z, a) from NOMINAL_ADULT_PATIENTS (subset of TRAIN_PATIENTS)
    if nominal_adult_obs is not None and nominal_adult_act is not None and len(nominal_adult_obs) > 0:
        nom_obs_t = torch.as_tensor(nominal_adult_obs, dtype=torch.float32)
        nom_act_t = torch.as_tensor(nominal_adult_act, dtype=torch.float32)
        nom_wins = extract_sliding_windows(nom_obs_t, window_len=window_len)
        n_nom, t_nom = nom_act_t.shape[0], nom_act_t.shape[1]
        eff_nom_roll = min(rollout_steps, max(1, t_nom - 2))
        hi_n = max(1, t_nom - eff_nom_roll + 1)
        lo_n = min(2, hi_n - 1)
        t_nom_arr = np.arange(lo_n, hi_n) if hi_n > lo_n else np.array([0])
        act_m_n = (nominal_adult_act[:, t_nom_arr, 1] > 0.2) | (nominal_adult_act[:, t_nom_arr, 0] > 0.08)
        n_act_ep, n_act_ti = np.where(act_m_n)
        n_act_t = t_nom_arr[n_act_ti] if len(n_act_ti) > 0 else t_nom_arr
        with torch.no_grad():
            nom_z = enc(nom_wins.reshape(-1, window_len, 3)).reshape(n_nom, nom_wins.shape[1], z_dim)
            nom_a = aenc(nom_act_t.reshape(-1, 2)).reshape(n_nom, t_nom, z_dim)

        pred.train()
        p_opt = torch.optim.AdamW(pred.parameters(), lr=lr, weight_decay=1e-4)
        cal_epochs = 35 if epochs >= 10 else max(2, epochs)
        p_sched = torch.optim.lr_scheduler.CosineAnnealingLR(p_opt, T_max=max(1, cal_epochs))
        offsets_z = torch.arange(-2, eff_nom_roll + 1, dtype=torch.long).unsqueeze(0)
        offsets_a = torch.arange(-2, eff_nom_roll, dtype=torch.long).unsqueeze(0)
        for _ in range(cal_epochs):
            for _b in range(16):
                n_a = min(batch_size // 2, len(n_act_ep)) if len(n_act_ep) > 0 else 0
                n_u = batch_size - n_a
                ep_u = rng.integers(0, n_nom, size=n_u)
                t_u = rng.choice(t_nom_arr, size=n_u)
                if n_a > 0:
                    sel = rng.integers(0, len(n_act_ep), size=n_a)
                    ep_idx_n = torch.as_tensor(np.concatenate([ep_u, n_act_ep[sel]]), dtype=torch.long)
                    t_idx_n = torch.as_tensor(np.concatenate([t_u, n_act_t[sel]]), dtype=torch.long)
                else:
                    ep_idx_n = torch.as_tensor(ep_u, dtype=torch.long)
                    t_idx_n = torch.as_tensor(t_u, dtype=torch.long)

                t_mz = (t_idx_n.unsqueeze(1) + offsets_z).clamp(min=0, max=nom_z.shape[1] - 1)
                t_ma = (t_idx_n.unsqueeze(1) + offsets_a).clamp(min=0, max=nom_a.shape[1] - 1)
                zb_sub = nom_z[ep_idx_n.unsqueeze(1), t_mz]
                ab_sub = nom_a[ep_idx_n.unsqueeze(1), t_ma]

                z_buf = [zb_sub[:, 0], zb_sub[:, 1], zb_sub[:, 2]]
                l1 = F.mse_loss(pred(torch.stack(z_buf, dim=1), ab_sub[:, 0:3]), zb_sub[:, 3])
                plosses = []
                for k in range(eff_nom_roll):
                    zn = pred(torch.stack(z_buf[-3:], dim=1), ab_sub[:, k : k + 3])
                    plosses.append(F.mse_loss(zn, zb_sub[:, 3 + k]))
                    z_buf.append(zn)
                loss_p = l1 + torch.stack(plosses).mean()
                p_opt.zero_grad(set_to_none=True)
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(pred.parameters(), 1.0)
                p_opt.step()
            p_sched.step()

    pred.eval()
    for p in pred.parameters():
        p.requires_grad_(False)

    # Held-out glucose probe R^2 on val_obs + causal insulin dose-response diagnostic on validation meal step
    va_obs_t = torch.as_tensor(val_obs, dtype=torch.float32)
    va_wins = extract_sliding_windows(va_obs_t, window_len=window_len)
    with torch.no_grad():
        va_z = enc(va_wins.reshape(-1, window_len, 3)).reshape(va_obs_t.shape[0], va_obs_t.shape[1], z_dim)
        va_y = va_obs_t[..., 0].reshape(-1)
        va_pred = readout(va_z.reshape(-1, z_dim))
        ss_res = float((va_y - va_pred).pow(2).sum().item())
        ss_tot = float((va_y - va_y.mean()).pow(2).sum().item())
        val_r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
        val_rmse = float((va_y - va_pred).pow(2).mean().sqrt().item())
        latent_std_mean = float(diag_std.mean().item())

        wrapper = FrozenT1DJEPAWrapper(enc, aenc, pred, readout, diag_mean=diag_mean, diag_std=diag_std)
        delta_bg_h6 = float("nan")
        act_src = val_act if val_act is not None else train_act
        obs_src_z = va_z if val_act is not None else enc(tr_wins[: min(16, tr_wins.shape[0])].reshape(-1, window_len, 3)).reshape(min(16, tr_wins.shape[0]), tr_wins.shape[1], z_dim)
        act_src_t = torch.as_tensor(act_src[: obs_src_z.shape[0]], dtype=torch.float32)
        if act_src_t.shape[1] >= 9:
            idxs = torch.nonzero(act_src_t[:, 2:-6, 1] > 0.25)
            if len(idxs) > 0:
                n0, t_rel = int(idxs[0, 0]), int(idxs[0, 1]) + 2
                meal_r = float(act_src_t[n0, t_rel, 1].item())
            else:
                n0, t_rel, meal_r = 0, 2, 2.5
            a_ctx = wrapper.encode_action(act_src_t[n0, t_rel - 2 : t_rel])
            bg_ends = {}
            for u0 in (0.0, 0.60):
                z_buf = [obs_src_z[n0 : n0 + 1, t_rel - 2], obs_src_z[n0 : n0 + 1, t_rel - 1], obs_src_z[n0 : n0 + 1, t_rel]]
                a_buf = [a_ctx[0:1], a_ctx[1:2]]
                for k in range(min(6, act_src_t.shape[1] - t_rel)):
                    ins_k = u0 if k == 0 else 0.022
                    m_k = meal_r if k == 0 else 0.0
                    ak = wrapper.encode_action(torch.tensor([[ins_k, m_k]], dtype=torch.float32))
                    a_buf.append(ak)
                    zn = wrapper.predict_next_raw(torch.stack(z_buf[-3:], dim=1), torch.stack(a_buf[-3:], dim=1))
                    z_buf.append(zn)
                bg_ends[u0] = float(wrapper.decode_glucose(z_buf[-1]).item())
            delta_bg_h6 = bg_ends[0.60] - bg_ends[0.0]

    stats = {
        "probe_val_r2": val_r2,
        "probe_val_rmse_mgdl": val_rmse,
        "latent_std_mean": latent_std_mean,
        "p0_meal_60g_delta_bg_h6": delta_bg_h6,
    }
    return wrapper, stats
