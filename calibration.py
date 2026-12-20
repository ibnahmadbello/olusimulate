"""S10 validation and calibration against digitised TD201 data.

Input CSV columns: ethanol_pct, N_rpm, torque_Nm, power_kW, bsfc_gkWh, egt_C
(wide open throttle, E0 to E12, one row per blend and speed).

Workflow (spec S10): pre-check -> calibrate on E0 only -> predict E2..E12 without retuning ->
IVC sensitivity -> errors -> accept/reject -> freeze with change log.
Step 10 (CNG and cylinder-pressure benchmarks) needs data that TD201 does not contain.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import si_engine_sim as s

FREE_PARAMS = ["gasoline.wiebe_a", "gasoline.wiebe_m", "gasoline.burn_dur_rad", "flame_dev_rad",
               "gasoline.eta_comb", "t_wall_K", "eta_mech", "f_exh"]
# fixed: geometry, IVC, EVO, fuel base properties
METRICS = {"power_kW": lambda m: m["P_brake_W"] / 1e3,
           "bsfc_gkWh": lambda m: m["BSFC_gkWh"],
           "egt_C": lambda m: m["EGT_C"]}
WEIGHT_KEYS = {"power_kW": "calib_w_power", "bsfc_gkWh": "calib_w_bsfc", "egt_C": "calib_w_egt"}
_PCT = 100.0


# ---- 1 and 2: load and pre-check ------------------------------------------------------
def load_data(path_or_df) -> pd.DataFrame:
    df = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df)
    need = {"ethanol_pct", "N_rpm", "torque_Nm", "power_kW", "bsfc_gkWh", "egt_C"}
    if not need <= set(df.columns):
        raise ValueError(f"missing columns: {sorted(need - set(df.columns))}")
    return df.sort_values(["ethanol_pct", "N_rpm"]).reset_index(drop=True)


def precheck(cfg: s.Config, df: pd.DataFrame, blend_lhv_override_MJkg: dict | None) -> list[str]:
    flags = []
    p_calc = df["torque_Nm"] * 2.0 * math.pi * df["N_rpm"] / 60.0 / 1e3
    diff = (p_calc - df["power_kW"]).abs() / df["power_kW"]
    tol = cfg.peek("precheck_power_torque_tol")
    for i in df.index[diff > tol]:
        flags.append(f"FLAG power vs torque*omega differs {diff[i]*_PCT:.1f} % "
                     f"(E{df.at[i,'ethanol_pct']:g}, {df.at[i,'N_rpm']:.0f} rpm)")
    lo = cfg.peek("precheck_bsfc_min_gkWh")
    if (df["bsfc_gkWh"] < lo).any():
        flags.append(f"FLAG BSFC axis: min {df['bsfc_gkWh'].min():.0f} g/kWh is below {lo:.0f}; "
                     "check axis range and units before calibrating")
    if not blend_lhv_override_MJkg:
        flags.append("FLAG blend LHV values are still PLACEHOLDER: digitise them from the paper's Figure 1")
    return flags


# ---- model evaluation -----------------------------------------------------------------
def _model_rows(cfg, df, extra=None):
    """Run the simulator for each data row. Returns list of metric dicts (None on failure)."""
    out = []
    for _, r in df.iterrows():
        ov = {"N_rpm": float(r.N_rpm), "ethanol_vol_frac": r.ethanol_pct / _PCT}
        if extra:
            ov.update(extra)
        lhv = (BLEND_LHV or {}).get(float(r.ethanol_pct))
        if lhv is not None and r.ethanol_pct > 0:
            ov["blend_lhv_override_Jkg"] = (lhv * 1e6, "CONFIRMED")
        try:
            res = s.simulate(cfg, "blend", ov)
            out.append({k: f(res.metrics) for k, f in METRICS.items()})
        except Exception:
            out.append(None)
    return out


BLEND_LHV: dict | None = None      # {ethanol_pct: LHV MJ/kg} digitised from Fig. 1, set by validate_and_calibrate


# ---- 4: calibrate on E0 ---------------------------------------------------------------
def calibrate_e0(cfg, df, free=FREE_PARAMS, max_nfev=60):
    e0 = df[df.ethanol_pct == 0]
    if e0.empty:
        raise ValueError("no E0 rows to calibrate on")
    bounds = []
    for n in free:
        b = cfg.param(n).bounds
        if b is None:
            raise s.ConfigError(f"free parameter {n} has no bounds in the configuration")
        bounds.append(b)
    lo, hi = np.array(bounds).T
    x0 = np.clip(np.array([cfg.peek(n) for n in free], float), lo, hi)
    w = {k: cfg.peek(WEIGHT_KEYS[k]) for k in METRICS}
    big = 1e3

    def resid(u):
        x = lo + u * (hi - lo)                                 # optimise in [0,1] scaled space
        trial = cfg.with_overrides({n: float(v) for n, v in zip(free, x)})
        rows = _model_rows(trial, e0)
        res = []
        for m, (_, r) in zip(rows, e0.iterrows()):
            for k in METRICS:
                res.append(big if m is None else math.sqrt(w[k]) * (m[k] - r[k]) / r[k])
        return np.array(res)

    u0 = (x0 - lo) / (hi - lo)
    fit = least_squares(resid, u0, bounds=(0.0, 1.0), diff_step=1e-3, max_nfev=max_nfev)
    x = lo + fit.x * (hi - lo)
    return {n: float(v) for n, v in zip(free, x)}, {"J": float(2 * fit.cost), "nfev": int(fit.nfev),
                                                   "message": fit.message, "success": bool(fit.success)}


# ---- 5 to 7: predictions, sensitivity, errors -------------------------------------------
def error_table(cfg, df) -> pd.DataFrame:
    rows = _model_rows(cfg, df)
    recs = []
    for m, (_, r) in zip(rows, df.iterrows()):
        for k in METRICS:
            mod = float("nan") if m is None else m[k]
            recs.append({"ethanol_pct": r.ethanol_pct, "N_rpm": r.N_rpm, "metric": k, "model": mod,
                         "data": r[k], "pct_error": (mod - r[k]) / r[k] * _PCT})
    return pd.DataFrame(recs)


def error_summary(err: pd.DataFrame) -> pd.DataFrame:
    g = err.groupby(["ethanol_pct", "metric"])
    return pd.DataFrame({
        "mean_abs_pct": g["pct_error"].apply(lambda x: x.abs().mean()),
        "max_abs_pct": g["pct_error"].apply(lambda x: x.abs().max()),
        "rmse": g.apply(lambda d: math.sqrt(((d["model"] - d["data"]) ** 2).mean()), include_groups=False),
    }).reset_index()


def ivc_sensitivity(cfg, df) -> pd.DataFrame:
    e0 = df[df.ethanol_pct == 0]
    recs = []
    for ivc in cfg.peek("sens_ivc_abdc_rad"):
        rows = _model_rows(cfg.with_overrides({"ivc_abdc_rad": ivc}), e0)
        for m, (_, r) in zip(rows, e0.iterrows()):
            for k in METRICS:
                recs.append({"ivc_abdc_deg": math.degrees(ivc), "N_rpm": r.N_rpm, "metric": k,
                             "value": float("nan") if m is None else m[k]})
    t = pd.DataFrame(recs)
    spread = t.groupby(["metric", "N_rpm"])["value"].agg(lambda v: (v.max() - v.min()) / v.mean() * _PCT)
    return t, spread.rename("spread_pct").reset_index()


# ---- 8: accept --------------------------------------------------------------------------
def accept(cfg, summary: pd.DataFrame) -> dict:
    lim = {"power_kW": cfg.peek("accept_e0_power"), "bsfc_gkWh": cfg.peek("accept_e0_bsfc"),
           "egt_C": cfg.peek("accept_e0_egt")}
    verdict, ok_all = {}, True
    for _, r in summary.iterrows():
        tol = lim[r.metric] if r.ethanol_pct == 0 else cfg.peek("accept_blend")
        ok = bool(r.max_abs_pct / _PCT <= tol)          # worst speed must be inside the threshold
        verdict[f"E{r.ethanol_pct:g}/{r.metric}"] = {"max_abs_pct": float(r.max_abs_pct),
                                                     "limit_pct": tol * _PCT, "pass": ok}
        ok_all &= ok
    return {"accepted": ok_all, "detail": verdict}


# ---- 9: freeze --------------------------------------------------------------------------
def freeze(cfg, calibrated: dict, out_dir):
    """Write calibrated values and a change log. Status tags are NOT upgraded here: whether a
    calibrated PLACEHOLDER/OPEN value counts as trusted is the supervisor's decision."""
    log = [{"parameter": n, "old": cfg.peek(n), "new": v,
            "reason": "S10 bounded least squares on TD201 E0 (power, BSFC, EGT)"}
           for n, v in calibrated.items()]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "frozen_parameters.json").write_text(json.dumps({"frozen": calibrated, "change_log": log}, indent=1))
    return cfg.with_overrides({n: v for n, v in calibrated.items()}), log


# ---- orchestration ----------------------------------------------------------------------
def validate_and_calibrate(source, data, out_dir, blend_lhv_override_MJkg=None, max_nfev=60):
    global BLEND_LHV
    BLEND_LHV = blend_lhv_override_MJkg
    cfg = source.fresh() if isinstance(source, s.Config) else s.load_config(source)
    df = load_data(data)
    flags = precheck(cfg, df, blend_lhv_override_MJkg)                                  # 1-2
    calibrated, fit = calibrate_e0(cfg, df, max_nfev=max_nfev)                          # 3-4
    cal_cfg = cfg.with_overrides(calibrated)
    err = error_table(cal_cfg, df)                                                      # 5, 7
    summ = error_summary(err)
    sens_tbl, sens_spread = ivc_sensitivity(cal_cfg, df)                                # 6
    verdict = accept(cal_cfg, summ)                                                     # 8
    frozen_cfg, change_log = freeze(cfg, calibrated, out_dir)                           # 9
    out = Path(out_dir)
    err.to_csv(out / "errors_by_point.csv", index=False)
    summ.to_csv(out / "errors_summary.csv", index=False)
    sens_tbl.to_csv(out / "ivc_sensitivity.csv", index=False)
    sens_spread.to_csv(out / "ivc_sensitivity_spread.csv", index=False)
    (out / "acceptance.json").write_text(json.dumps(verdict, indent=1))
    flags.append("TODO step 10: separate benchmarks for CNG and for cylinder-pressure traces")
    return {"flags": flags, "calibrated": calibrated, "fit": fit, "errors": err, "summary": summ,
            "ivc_spread": sens_spread, "acceptance": verdict, "frozen_cfg": frozen_cfg,
            "change_log": change_log}
