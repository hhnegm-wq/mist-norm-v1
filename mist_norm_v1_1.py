#!/usr/bin/env python3
"""
MIST-NORM v1.1
Coupled Advection-Diffusion-Accumulation Framework for Projecting Near-Field
226Ra Dynamics Around Phosphate Facilities Under IPCC AR6 Climate Scenarios.
License: MIT
"""

from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np


@dataclass(frozen=True)
class ModelConfig:
    n_theta: int = 72
    r_max: float = 500.0
    dr: float = 5.0
    t_start: int = 1975
    t_cal: int = 2024
    t_end: int = 2075
    dt: float = 1.0 / 12.0
    lambda_ref: float = 0.0213
    delta_lambda: float = 0.18
    theta_0_deg: float = 315.0
    kappa: float = 0.0
    u_ref: float = 3.5
    K_h: float = 5.0
    C_bg: float = 33.2
    C_bg_sd: float = 3.7
    C_peri_obs: float = 748.7
    C_peri_sd: float = 61.4
    C_Th_bg: float = 16.2
    C_K_bg: float = 348.0
    T_ref: float = 23.0
    P_ref: float = 5.0
    gamma_T: float = 0.035
    alpha_u: float = 0.50
    lambda_Ra: float = np.log(2.0) / 1600.0
    k_l0: float = 1.8e-3
    alpha_l: float = 1.2
    k_r0: float = 9.6e-4
    beta_r: float = 1.5
    N_events: float = 2.5
    mean_I_ep: float = 2.0
    seed: int = 18
    n_mc: int = 5000


SCENARIOS = {
    "Stationary": {"rT": 0.000, "rP": 0.000, "ru": 0.000},
    "SSP2-4.5":   {"rT": 0.032, "rP": -0.002, "ru": 0.002},
    "SSP5-8.5":   {"rT": 0.055, "rP": -0.005, "ru": 0.004},
}


def build_grids(cfg: ModelConfig):
    theta = np.deg2rad(np.linspace(0.0, 360.0, cfg.n_theta, endpoint=False))
    r = np.concatenate(([0.0, 2.0], np.arange(cfg.dr, cfg.r_max + cfg.dr, cfg.dr)))
    return r, theta


def generate_stochastic_storms(cfg: ModelConfig):
    rng = np.random.default_rng(cfg.seed)
    n_steps = int(round((cfg.t_end - cfg.t_start) / cfg.dt))
    I_ep = np.zeros(n_steps)
    for m in range(n_steps):
        n_ev = rng.poisson(cfg.N_events * cfg.dt)
        if n_ev > 0:
            I_ep[m] = rng.exponential(cfg.mean_I_ep, size=n_ev).sum()
    return I_ep


def run_single_simulation(
    cfg: ModelConfig,
    r: np.ndarray,
    theta: np.ndarray,
    I_ep: np.ndarray,
    scenario: str = "SSP5-8.5",
    lambda_ref: float | None = None,
    delta_lambda: float | None = None,
    gamma_T: float | None = None,
    alpha_u: float | None = None,
    u_ref: float | None = None,
    k_l0: float | None = None,
    k_r0: float | None = None,
    K_h: float | None = None,
    C_bg: float | None = None,
    C_peri_target: float | None = None,
    Scal_fixed: float | None = None,
    irrigation_kleach: float | None = None,
    tillage_fmix: float = 1.0,
):
    lam_r = cfg.lambda_ref if lambda_ref is None else lambda_ref
    d_lam = cfg.delta_lambda if delta_lambda is None else delta_lambda
    g_T = cfg.gamma_T if gamma_T is None else gamma_T
    a_u = cfg.alpha_u if alpha_u is None else alpha_u
    u_r = cfg.u_ref if u_ref is None else u_ref
    kl_0 = cfg.k_l0 if k_l0 is None else k_l0
    kr_0 = cfg.k_r0 if k_r0 is None else k_r0
    Kh_val = cfg.K_h if K_h is None else K_h
    bg = cfg.C_bg if C_bg is None else C_bg
    peri_obs = cfg.C_peri_obs if C_peri_target is None else C_peri_target

    n_hist = int(round((cfg.t_cal - cfg.t_start) / cfg.dt))
    n_proj = int(round((cfg.t_end - cfg.t_cal) / cfg.dt))

    t_h = np.arange(n_hist) * cfg.dt
    T_h = cfg.T_ref + 0.030 * t_h
    P_h = np.maximum(0.5, cfg.P_ref * (1.0 - 0.003 * t_h))
    u_h = u_r * (1.0 + 0.002 * t_h)

    T_2024 = cfg.T_ref + 0.030 * (cfg.t_cal - cfg.t_start)
    P_2024 = max(0.5, cfg.P_ref * (1.0 - 0.003 * (cfg.t_cal - cfg.t_start)))
    u_2024 = u_r * (1.0 + 0.002 * (cfg.t_cal - cfg.t_start))

    rates = SCENARIOS[scenario]
    t_p = np.arange(n_proj) * cfg.dt
    T_p = T_2024 + rates["rT"] * t_p
    P_p = np.maximum(0.5, P_2024 * (1.0 + rates["rP"] * t_p))
    u_p = u_2024 * (1.0 + rates["ru"] * t_p)

    T_all = np.concatenate([T_h, T_p])
    P_all = np.concatenate([P_h, P_p])
    u_all = np.concatenate([u_h, u_p])

    F_cc = np.exp(g_T * (T_all - cfg.T_ref)) * (u_all / u_r) ** a_u
    vd_over_h = Kh_val * lam_r**2 + u_r * lam_r
    lam_eff = (u_all / (2.0 * Kh_val)) * (
        np.sqrt(1.0 + 4.0 * Kh_val * vd_over_h / (u_all**2)) - 1.0
    )

    if irrigation_kleach is None:
        k_leach = kl_0 * (P_all / cfg.P_ref) ** cfg.alpha_l
    else:
        k_leach = np.full_like(P_all, irrigation_kleach)

    k_loss = cfg.lambda_Ra + k_leach + kr_0 * (I_ep ** cfg.beta_r)

    theta_0 = np.deg2rad(cfg.theta_0_deg)
    f_ang = np.exp(cfg.kappa * (np.cos(theta - theta_0) - 1.0))
    ang_decay = 1.0 - d_lam * np.cos(theta - theta_0)

    A_unit = np.zeros((len(r), len(theta)))
    A_2024_unit = None
    A_2050_unit = None
    idx_2050 = n_hist + int(round((2050 - cfg.t_cal) / cfg.dt)) - 1

    for m in range(n_hist + n_proj):
        phi = f_ang[None, :] * np.exp(-lam_eff[m] * r[:, None] * ang_decay[None, :])
        A_unit = A_unit * (1.0 - cfg.dt * k_loss[m]) + cfg.dt * (F_cc[m] / tillage_fmix) * phi
        if m == n_hist - 1:
            A_2024_unit = A_unit.copy()
        elif m == idx_2050:
            A_2050_unit = A_unit.copy()

    idx_r2 = int(np.where(r == 2.0)[0][0])
    Scal = (peri_obs - bg) / A_2024_unit[idx_r2, :].mean() if Scal_fixed is None else Scal_fixed

    return {
        "Scal": Scal,
        "C_2024": bg + Scal * A_2024_unit,
        "C_2050": bg + Scal * A_2050_unit,
        "C_2075": bg + Scal * A_unit,
    }


def contour_metrics(cfg: ModelConfig, r: np.ndarray, theta: np.ndarray, C_field: np.ndarray):
    C_thresh = 370.0 - (1.43 * cfg.C_Th_bg + 0.077 * cfg.C_K_bg)
    dtheta = 2.0 * np.pi / len(theta)
    r_370 = np.zeros(len(theta))
    for j in range(len(theta)):
        col = C_field[:, j]
        if col[0] <= C_thresh:
            r_370[j] = 0.0
        elif col[-1] >= C_thresh:
            r_370[j] = r[-1]
        else:
            k = int(np.where(col <= C_thresh)[0][0])
            r0, r1, c0, c1 = r[k - 1], r[k], col[k - 1], col[k]
            r_370[j] = r0 + (C_thresh - c0) * (r1 - r0) / (c1 - c0)

    area_m2 = 0.5 * np.sum(r_370**2) * dtheta
    idx_nw = int(np.where(np.isclose(np.rad2deg(theta), 315.0))[0][0])
    idx_s = int(np.where(np.isclose(np.rad2deg(theta), 180.0))[0][0])
    return {
        "r_mean_m": float(r_370.mean()),
        "r_NW_m": float(r_370[idx_nw]),
        "r_S_m": float(r_370[idx_s]),
        "area_m2": float(area_m2),
    }


def run_oat_sensitivity(cfg: ModelConfig, r: np.ndarray, theta: np.ndarray, I_ep: np.ndarray, Scal_base: float):
    base = run_single_simulation(cfg, r, theta, I_ep, scenario="SSP5-8.5", Scal_fixed=Scal_base)["C_2075"]
    idx_p, idx_z2 = int(np.where(r == 2.0)[0][0]), int(np.where(r == 75.0)[0][0])
    base_p, base_z2 = float(base[idx_p].mean()), float(base[idx_z2].mean())

    params = {
        "lambda_ref": cfg.lambda_ref,
        "delta_lambda": cfg.delta_lambda,
        "gamma_T": cfg.gamma_T,
        "alpha_u": cfg.alpha_u,
        "u_ref": cfg.u_ref,
        "K_h": cfg.K_h,
        "k_l0": cfg.k_l0,
        "k_r0": cfg.k_r0,
    }
    oat_rows = []
    for name, val in params.items():
        low_out = run_single_simulation(cfg, r, theta, I_ep, scenario="SSP5-8.5", Scal_fixed=Scal_base, **{name: val * 0.7})["C_2075"]
        high_out = run_single_simulation(cfg, r, theta, I_ep, scenario="SSP5-8.5", Scal_fixed=Scal_base, **{name: val * 1.3})["C_2075"]
        oat_rows.append({
            "parameter": name,
            "dC_peri_minus30": float(low_out[idx_p].mean()) - base_p,
            "dC_peri_plus30": float(high_out[idx_p].mean()) - base_p,
            "dC_z2_minus30": float(low_out[idx_z2].mean()) - base_z2,
            "dC_z2_plus30": float(high_out[idx_z2].mean()) - base_z2,
        })
    return oat_rows


def main():
    cfg = ModelConfig()
    r, theta = build_grids(cfg)
    I_ep = generate_stochastic_storms(cfg)
    runs = {sc: run_single_simulation(cfg, r, theta, I_ep, scenario=sc) for sc in SCENARIOS}
    Scal = runs["SSP5-8.5"]["Scal"]

    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    zones = [("Perimeter", 2.0), ("Zone_I", 25.0), ("Zone_II", 75.0), ("Zone_III", 130.0)]

    with open(out_dir / "summary_2075_projections.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Zone", "r_m", "2024_Base", "2075_Stationary", "2075_SSP2_45", "2075_SSP5_85"])
        for name, rv in zones:
            idx = int(np.where(r == rv)[0][0])
            w.writerow([
                name, rv,
                round(float(runs["SSP5-8.5"]["C_2024"][idx].mean()), 1),
                round(float(runs["Stationary"]["C_2075"][idx].mean()), 1),
                round(float(runs["SSP2-4.5"]["C_2075"][idx].mean()), 1),
                round(float(runs["SSP5-8.5"]["C_2075"][idx].mean()), 1),
            ])

    oat_rows = run_oat_sensitivity(cfg, r, theta, I_ep, Scal)
    with open(out_dir / "oat_sensitivity_2075.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oat_rows[0].keys()))
        w.writeheader()
        w.writerows(oat_rows)

    print(f"Completed MIST-NORM v1.1 run (Scal = {Scal:.2f} Bq kg^-1 yr^-1). Results saved to outputs/.")


if __name__ == "__main__":
    main()