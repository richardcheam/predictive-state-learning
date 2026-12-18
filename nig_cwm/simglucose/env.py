"""Headless FDA UVA/Padova (simglucose) T1D environment wrapper with hidden physiology shifts & snapshots."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import simglucose
from simglucose.patient.t1dpatient import Action, T1DPatient
from simglucose.sensor.cgm import CGMSensor

os.environ.setdefault("MPLBACKEND", "Agg")

TRAIN_PATIENTS: tuple[str, ...] = (
    *(f"adult#{i:03d}" for i in range(1, 7)),
    *(f"adolescent#{i:03d}" for i in range(1, 7)),
    *(f"child#{i:03d}" for i in range(1, 7)),
)
TEST_PATIENTS: tuple[str, ...] = (
    *(f"adult#{i:03d}" for i in range(7, 11)),
    *(f"adolescent#{i:03d}" for i in range(7, 11)),
    *(f"child#{i:03d}" for i in range(7, 11)),
)
NOMINAL_ADULT_PATIENTS: tuple[str, ...] = tuple(f"adult#{i:03d}" for i in range(1, 7))

_PKG_DIR = Path(simglucose.__file__).parent
_VPATIENT_DF = pd.read_csv(_PKG_DIR / "params" / "vpatient_params.csv").set_index("Name")
_QUEST_DF = pd.read_csv(_PKG_DIR / "params" / "Quest.csv").set_index("Name")
_CGM_DF = pd.read_csv(_PKG_DIR / "params" / "sensor_params.csv").set_index("Name")


@dataclass(frozen=True)
class T1DPhysicsConfig:
    """Hidden episode patient physiology & dynamical shift parameters (Oracle-only)."""

    patient_name: str = "adult#001"
    sensitivity_mult: float = 1.0  # scales peripheral Vmx & hepatic kp3
    ke2_override: float | None = None  # renal clearance threshold in mg/kg (nominal 339.0 ~ 180 mg/dL)
    ke1_override: float | None = None  # renal clearance slope (nominal 0.0005; elevated under low-threshold shift)
    u_sat_threshold: float = 10.0  # subcutaneous insulin absorption saturation U/min (default unclipped)
    ood_shock: str = "none"  # "none", "unannounced_meal", "pump_occlusion", "cgm_drift"
    ood_onset_step: int = 36
    ood_magnitude: float = 0.0

    def to_oracle_vector(self) -> np.ndarray:
        """Return compact 10-D ground-truth physiology & shift vector for diagnostic Oracle ONLY."""
        row = _VPATIENT_DF.loc[self.patient_name]
        qrow = _QUEST_DF.loc[self.patient_name]
        eff_ke2 = float(row["ke2"]) if self.ke2_override is None else float(self.ke2_override)
        eff_ke1 = float(row["ke1"]) if self.ke1_override is None else float(self.ke1_override)
        sat_active = 1.0 if self.u_sat_threshold < 2.0 else 0.0
        sat_norm = float(np.clip((0.5 - min(self.u_sat_threshold, 0.5)) / 0.4, 0.0, 1.5))
        return np.array(
            [
                float(self.sensitivity_mult) - 1.0,
                float(row["BW"]) / 70.0 - 1.0,
                float(row["Vmx"]) * float(self.sensitivity_mult) / 0.05 - 1.0,
                float(row["kp3"]) * float(self.sensitivity_mult) / 0.01 - 1.0,
                float(row["u2ss"]) / 1.4 - 1.0,
                float(qrow["CR"]) / 15.0 - 1.0,
                float(qrow["CF"]) / 20.0 - 1.0,
                (eff_ke2 - 339.0) / 100.0,
                eff_ke1 / 0.001,
                sat_active * sat_norm,
            ],
            dtype=np.float32,
        )


def sample_t1d_regime(rng: np.random.Generator, regime: str) -> tuple[T1DPhysicsConfig, T1DPhysicsConfig | None]:
    """Sample (phys1, phys2_midswitch) strictly respecting disjoint patient split & unseen OOD R3."""
    if regime in ("nominal", "regime0_nominal", "pretrain_adult_nominal"):
        pname = str(rng.choice(NOMINAL_ADULT_PATIENTS))
        return T1DPhysicsConfig(patient_name=pname), None

    if regime == "pretrain_nominal":
        pname = str(rng.choice(TRAIN_PATIENTS))
        return T1DPhysicsConfig(patient_name=pname), None

    if regime == "train":
        pname = str(rng.choice(TRAIN_PATIENTS))
        kind = int(rng.integers(0, 4))
        sens = float(rng.uniform(0.45, 1.90))
        ke2 = float(rng.uniform(190.0, 340.0)) if kind in (1, 3) else None
        ke1 = float(rng.uniform(0.0015, 0.0035)) if kind in (1, 3) else None
        u_sat = float(rng.uniform(0.10, 0.40)) if kind in (2, 3) else 10.0
        return (
            T1DPhysicsConfig(
                patient_name=pname,
                sensitivity_mult=sens,
                ke2_override=ke2,
                ke1_override=ke1,
                u_sat_threshold=u_sat,
            ),
            None,
        )

    if regime == "regime1_mult":
        pname = str(rng.choice(TEST_PATIENTS))
        sens = float(rng.choice([0.50, 0.60, 1.50, 1.80]))
        return T1DPhysicsConfig(patient_name=pname, sensitivity_mult=sens), None

    if regime == "regime2_switch":
        pname = str(rng.choice(TEST_PATIENTS))
        sens = float(rng.uniform(0.70, 1.45))
        ke2 = float(rng.uniform(200.0, 310.0))
        ke1 = float(rng.uniform(0.0020, 0.0035))
        u_sat = float(rng.uniform(0.12, 0.35))
        return (
            T1DPhysicsConfig(
                patient_name=pname,
                sensitivity_mult=sens,
                ke2_override=ke2,
                ke1_override=ke1,
                u_sat_threshold=u_sat,
            ),
            None,
        )

    if regime == "regime3_ood":
        pname = str(rng.choice(TEST_PATIENTS))
        shock = str(rng.choice(["unannounced_meal", "pump_occlusion", "cgm_drift"]))
        onset = int(rng.integers(24, 38))
        mag = (
            float(rng.uniform(55.0, 85.0))
            if shock == "unannounced_meal"
            else (float(rng.uniform(50.0, 85.0)) if shock == "cgm_drift" else 1.0)
        )
        return (
            T1DPhysicsConfig(
                patient_name=pname,
                sensitivity_mult=float(rng.uniform(0.85, 1.25)),
                ood_shock=shock,
                ood_onset_step=onset,
                ood_magnitude=mag,
            ),
            None,
        )

    if regime == "regime4_midswitch":
        pname = str(rng.choice(TEST_PATIENTS))
        s1 = float(rng.uniform(0.55, 0.80))
        s2 = float(rng.uniform(1.55, 2.00))
        return (
            T1DPhysicsConfig(patient_name=pname, sensitivity_mult=s1),
            T1DPhysicsConfig(patient_name=pname, sensitivity_mult=s2),
        )

    raise ValueError(f"Unknown T1D regime: {regime}")


def sample_daily_meal_schedule(rng: np.random.Generator, n_steps: int = 72, dt_min: int = 20) -> np.ndarray:
    """Sample announced daily CHO schedule (grams deposited at meal start step)."""
    meals = np.zeros(n_steps, dtype=np.float32)
    # 3 meals (breakfast ~7h, lunch ~12h, dinner ~18h) + optional snack (~15h) at 20-min steps
    centers_hr = [6.5, 12.0, 18.0]
    grams_bounds = [(35.0, 60.0), (50.0, 80.0), (50.0, 85.0)]
    for ch, (glo, ghi) in zip(centers_hr, grams_bounds):
        step = int(round((ch * 60.0 + float(rng.uniform(-40.0, 40.0))) / dt_min))
        step = max(2, min(n_steps - 8, step))
        meals[step] += float(rng.uniform(glo, ghi))
    if rng.random() < 0.5:
        step_sn = int(round((15.0 * 60.0 + float(rng.uniform(-30.0, 30.0))) / dt_min))
        step_sn = max(2, min(n_steps - 8, step_sn))
        meals[step_sn] += float(rng.uniform(15.0, 30.0))
    return meals


def nominal_basal_rate(patient_name: str) -> float:
    row = _VPATIENT_DF.loc[patient_name]
    return float(row["u2ss"] * row["BW"] / 6000.0)


def nominal_quest_cr_cf(patient_name: str) -> tuple[float, float]:
    q = _QUEST_DF.loc[patient_name]
    return float(q["CR"]), float(q["CF"])


def compute_glycemic_metrics(glucose_mgdl: np.ndarray) -> dict[str, float]:
    """Compute standard clinical Time-in-Range (70-180), hypo (<70, <54), hyper (>180), and LBGI."""
    g = np.asarray(glucose_mgdl, dtype=np.float64)
    g_safe = np.clip(g, 1.0, 1000.0)
    f_bg = 1.509 * (np.power(np.log(g_safe), 1.084) - 5.381)
    rl = 10.0 * np.square(np.minimum(f_bg, 0.0))
    return {
        "tir_pct": float(100.0 * np.mean((g >= 70.0) & (g <= 180.0))),
        "hypo_pct": float(100.0 * np.mean(g < 70.0)),
        "severe_hypo_pct": float(100.0 * np.mean(g < 54.0)),
        "hyper_pct": float(100.0 * np.mean(g > 180.0)),
        "lbgi": float(np.mean(rl)),
        "mean_bg": float(np.mean(g)),
    }


class ShiftedSimglucoseEnv:
    """20-min decision interval (exact 1-min ODE substeps) T1D simulator with zero-leakage observations."""

    def __init__(self, dt_min: int = 20, sensor_name: str = "GuardianRT") -> None:
        self.dt_min = int(dt_min)
        self.sensor_name = str(sensor_name)
        self.physics = T1DPhysicsConfig()
        self.patient: T1DPatient | None = None
        self.sensor: CGMSensor | None = None
        self._base_params: pd.Series | None = None
        self.step_idx: int = 0
        self.overflow_depot_u: float = 0.0
        self.last_cgm: float = 140.0
        self.last_bg_true: float = 140.0
        self._rng = np.random.default_rng(0)
        self._noise_sigma = 6.5  # realistic AR(1)/GuardianRT CGM sensor noise std (mg/dL)
        self._cgm_noise = 0.0

    def reset(
        self,
        *,
        seed: int,
        physics: T1DPhysicsConfig | None = None,
        random_init_bg: bool = False,
    ) -> np.ndarray:
        self.physics = physics or T1DPhysicsConfig()
        self._rng = np.random.default_rng(seed)
        raw_params = _VPATIENT_DF.loc[self.physics.patient_name].copy()
        self._base_params = raw_params.copy()
        self.patient = T1DPatient.withName(self.physics.patient_name, random_init_bg=random_init_bg, seed=seed)
        self._apply_physics(self.physics)
        self.step_idx = 0
        self.overflow_depot_u = 0.0
        self.last_bg_true = float(self.patient.observation.Gsub)
        self._cgm_noise = float(self._rng.normal(0.0, self._noise_sigma))
        self.last_cgm = float(np.clip(self.last_bg_true + self._cgm_noise, 39.0, 600.0))
        return np.array([self.last_cgm, 0.022, 0.0], dtype=np.float32)

    def _apply_physics(self, phys: T1DPhysicsConfig) -> None:
        assert self.patient is not None and self._base_params is not None
        p = self._base_params.copy()
        p["Vmx"] = float(p["Vmx"]) * float(phys.sensitivity_mult)
        p["kp3"] = float(p["kp3"]) * float(phys.sensitivity_mult)
        if phys.ke2_override is not None:
            p["ke2"] = float(phys.ke2_override)
        if phys.ke1_override is not None:
            p["ke1"] = float(phys.ke1_override)
        self.patient._params = p

    def set_physics(self, physics: T1DPhysicsConfig) -> None:
        self.physics = physics
        self._apply_physics(physics)

    def step(
        self,
        insulin_u_per_min: float,
        announced_meal_g: float = 0.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Advance dt_min (exact 1-min ODE substeps); return obs=(cgm, ins_cmd, meal_announced_rate), info."""
        assert self.patient is not None
        phys = self.physics
        ins_cmd = float(np.clip(insulin_u_per_min, 0.0, 1.0))
        meal_ann = float(max(0.0, announced_meal_g))

        # OOD unannounced meal injection at onset step
        actual_meal = meal_ann
        if phys.ood_shock == "unannounced_meal" and self.step_idx == phys.ood_onset_step:
            actual_meal += float(phys.ood_magnitude)

        # Apply pump occlusion or subcutaneous absorption saturation at each 1-min substep
        for m in range(self.dt_min):
            if phys.ood_shock == "pump_occlusion" and self.step_idx >= phys.ood_onset_step:
                u_eff = 0.0
            elif ins_cmd > phys.u_sat_threshold:
                u_cap = float(phys.u_sat_threshold)
                self.overflow_depot_u += ins_cmd - u_cap
                u_eff = u_cap
            else:
                drain = min(self.overflow_depot_u, max(0.0, 0.25 * float(phys.u_sat_threshold)))
                self.overflow_depot_u -= drain
                u_eff = ins_cmd + drain

            cho_arg = actual_meal if m == 0 else 0.0
            self.patient.step(Action(insulin=u_eff, CHO=cho_arg))

        self.step_idx += 1
        bg_true = float(self.patient.observation.Gsub)
        self.last_bg_true = bg_true

        # AR(1) GuardianRT-scale sensor noise + optional OOD CGM fault drift
        rho = 0.70
        innov_std = self._noise_sigma * np.sqrt(1.0 - rho * rho)
        self._cgm_noise = rho * self._cgm_noise + float(self._rng.normal(0.0, innov_std))
        drift = 0.0
        if phys.ood_shock == "cgm_drift" and self.step_idx >= phys.ood_onset_step:
            frac = min(1.0, (self.step_idx - phys.ood_onset_step + 1) / 4.0)
            drift = float(phys.ood_magnitude) * frac

        cgm = float(np.clip(bg_true + self._cgm_noise + drift, 39.0, 600.0))
        self.last_cgm = cgm
        meal_obs_rate = meal_ann / float(self.dt_min)
        obs = np.array([cgm, ins_cmd, meal_obs_rate], dtype=np.float32)
        return obs, {"bg_true": bg_true, "cgm": cgm, "depot_u": self.overflow_depot_u}

    def get_snapshot(self) -> dict[str, Any]:
        """Exact simulator state snapshot strictly for paired counterfactual & Gate 1 checks."""
        assert self.patient is not None and self._base_params is not None
        return {
            "state": self.patient.state.copy(),
            "t": int(self.patient.t),
            "last_Qsto": float(self.patient._last_Qsto),
            "last_foodtaken": float(self.patient._last_foodtaken),
            "is_eating": bool(self.patient.is_eating),
            "last_action": self.patient._last_action,
            "planned_meal": float(self.patient.planned_meal),
            "base_params": self._base_params.copy(),
            "physics": asdict(self.physics),
            "step_idx": int(self.step_idx),
            "overflow_depot_u": float(self.overflow_depot_u),
            "last_cgm": float(self.last_cgm),
            "last_bg_true": float(self.last_bg_true),
            "cgm_noise": float(self._cgm_noise),
            "rng_state": self._rng.bit_generator.state,
        }

    def restore_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore exact ODE + depot + sensor state cleanly."""
        self.physics = T1DPhysicsConfig(**snap["physics"])
        self._base_params = snap["base_params"].copy()
        p = T1DPatient.withName(self.physics.patient_name, init_state=snap["state"].copy())
        p._odesolver.set_initial_value(snap["state"].copy(), snap["t"])
        p._last_Qsto = float(snap["last_Qsto"])
        p._last_foodtaken = float(snap["last_foodtaken"])
        p.is_eating = bool(snap["is_eating"])
        p._last_action = snap["last_action"]
        p.planned_meal = float(snap["planned_meal"])
        self.patient = p
        self._apply_physics(self.physics)
        self.step_idx = int(snap["step_idx"])
        self.overflow_depot_u = float(snap["overflow_depot_u"])
        self.last_cgm = float(snap["last_cgm"])
        self.last_bg_true = float(snap["last_bg_true"])
        self._cgm_noise = float(snap["cgm_noise"])
        self._rng.bit_generator.state = snap["rng_state"]
