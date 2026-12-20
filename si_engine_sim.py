"""SI multi-fuel engine cycle simulator (Objective 1), steps S0 to S9.

Rules followed (spec section 1):
  * SI units inside the code; angles in radians. Degrees appear only in the JSON
    configuration (converted once at load) and in printed reports.
  * Every engineering number comes from the configuration, each with a status tag
    (CONFIRMED, ASSUMED, PLACEHOLDER, OPEN) and a source note. Only unit-conversion
    factors and structural constants (4-stroke, 60 s/min, ...) are named constants here.
  * A result is validated only if every parameter that was actually read during the run
    is CONFIRMED or ASSUMED (reads are tracked by Config.get).
  * All derivatives are with respect to theta in radians.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

# numpy 2 removed trapz; numpy < 2 has no trapezoid
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# ---- structural and unit constants (not engineering inputs) ----------------------------
_S_PER_MIN = 60.0
_REV_PER_CYCLE = 2.0            # four-stroke: 720 deg per cycle -> N/120 cycles per second
_PA_PER_KPA = 1.0e3
_PA_PER_BAR = 1.0e5
_J_PER_MJ = 1.0e6
_G_PER_KG = 1.0e3
_W_PER_KW = 1.0e3
_S_PER_HOUR = 3600.0
_MJ_PER_KWH = 3.6
_S_PER_MS = 1.0e-3
_RAD_PER_DEG = math.pi / 180.0

STATUSES = ("CONFIRMED", "ASSUMED", "PLACEHOLDER", "OPEN")
TRUSTED = ("CONFIRMED", "ASSUMED")

# configuration unit -> SI factor (applied once at load)
_UNIT_TO_SI = {
    "mm": 1e-3, "m": 1.0, "deg": _RAD_PER_DEG, "rad": 1.0, "bar": _PA_PER_BAR, "Pa": 1.0,
    "cc": 1e-6, "m3": 1.0, "K": 1.0, "C": 1.0, "rpm": 1.0, "-": 1.0, "J/(kg K)": 1.0,
    "MJ/kg": _J_PER_MJ, "J/kg": 1.0, "kg/kg": 1.0, "g/cm3": 1e3, "kg/m3": 1.0,
    "kg/mol": 1.0, "J/(mol K)": 1.0, "mol/mol": 1.0, "g/kWh": 1.0,
}


class ConfigError(ValueError):
    pass


class CombustionError(ValueError):
    pass


class CrossCheckError(RuntimeError):
    pass


# ======================================================================================
# S0  configuration
# ======================================================================================
@dataclass(frozen=True)
class Param:
    name: str
    value: object                 # SI float, or list of SI floats
    status: str
    source: str
    unit_cfg: str = "-"
    bounds: tuple | None = None   # SI


class Config:
    """Parameter store. get() records which parameters feed a run (for the validated flag)."""

    def __init__(self, params: dict[str, Param]):
        self._p = dict(params)
        self.used: set[str] = set()

    # -- access
    def get(self, name):
        try:
            p = self._p[name]
        except KeyError:
            raise ConfigError(f"unknown parameter '{name}'") from None
        self.used.add(name)
        return p.value

    def peek(self, name):
        """Read without marking the parameter as feeding the result."""
        return self._p[name].value

    def has(self, name):
        return name in self._p

    def param(self, name) -> Param:
        return self._p[name]

    def names(self):
        return list(self._p)

    # -- copies
    def fresh(self) -> "Config":
        return Config(self._p)

    def with_overrides(self, overrides: dict) -> "Config":
        """overrides: name -> value (SI) or (value, status). New names need (value, status)."""
        new = Config(self._p)
        for k, v in overrides.items():
            value, status = v if isinstance(v, tuple) else (v, None)
            if k in new._p:
                old = new._p[k]
                new._p[k] = replace(old, value=value, status=status or old.status,
                                    source=old.source + " | run-time override")
            else:
                if status is None:
                    raise ConfigError(f"new parameter '{k}' needs a status tag")
                new._p[k] = Param(k, value, status, "run-time override")
        return new

    # -- reporting
    def snapshot(self, used_only=False) -> dict:
        names = sorted(self.used) if used_only else sorted(self._p)
        return {n: {"value": self._p[n].value, "status": self._p[n].status,
                    "source": self._p[n].source} for n in names}

    def untrusted_used(self) -> list[str]:
        return sorted(n for n in self.used if self._p[n].status not in TRUSTED)

    def validated(self) -> bool:
        return not self.untrusted_used()


def _convert(value, unit):
    try:
        f = _UNIT_TO_SI[unit]
    except KeyError:
        raise ConfigError(f"unknown unit '{unit}'") from None
    if isinstance(value, list):
        return [v * f for v in value]
    return value * f


def load_config(path) -> Config:
    raw = json.loads(Path(path).read_text())
    params = {}
    for e in raw["parameters"]:
        if e["status"] not in STATUSES:
            raise ConfigError(f"{e['name']}: bad status '{e['status']}'")
        b = e.get("bounds")
        params[e["name"]] = Param(
            e["name"], _convert(e["value"], e["unit"]), e["status"], e["source"], e["unit"],
            tuple(_convert(list(b), e["unit"])) if b else None)
    return Config(params)


def parameter_report(cfg: Config) -> list[dict]:
    """Every parameter that is not CONFIRMED."""
    return [{"name": n, "value": p.value, "status": p.status, "source": p.source}
            for n, p in sorted(cfg._p.items()) if p.status != "CONFIRMED"]


def load_and_check_parameters(source, overrides=None):
    """S0. Returns (cfg, report, validated_provisional, log).
    validated_provisional is TRUE only if no PLACEHOLDER/OPEN parameter exists at all;
    the final flag of a run uses only the parameters that run actually read."""
    cfg = source.fresh() if isinstance(source, Config) else load_config(source)
    if overrides:
        cfg = cfg.with_overrides(overrides)
    log = []
    pk = cfg.peek
    bore, stroke = pk("bore_m"), pk("stroke_m")
    vd = math.pi / 4.0 * bore ** 2 * stroke
    vd_rep = pk("disp_reported_m3")
    mism = abs(vd - vd_rep) / vd_rep
    if mism > pk("limit_vd_mismatch"):
        log.append(f"FLAG displacement: computed {vd*1e6:.1f} cc vs reported {vd_rep*1e6:.1f} cc "
                   f"({mism*100:.1f} % mismatch, decision gate 1)")
    amax = pk("limit_valve_angle_max_rad")
    if not 0 < pk("ivc_abdc_rad") < amax:
        raise ConfigError("IVC must be between 0 and 90 deg")
    if not 0 < pk("evo_bbdc_rad") < amax:
        raise ConfigError("EVO must be between 0 and 90 deg")
    if not pk("limit_phi_min") <= pk("phi") <= pk("limit_phi_max"):
        raise ConfigError("phi outside 0.6 to 1.4")
    if not 0.0 <= pk("ethanol_vol_frac") <= 1.0:
        raise ConfigError("ethanol volume fraction outside 0 to 1")
    if pk("N_rpm") <= 0:
        raise ConfigError("N must be positive")
    if pk("residual_fraction") != 0.0:
        raise ConfigError("residual gas is excluded in version 1 (must be 0)")
    report = parameter_report(cfg)
    prelim = not any(p["status"] in ("PLACEHOLDER", "OPEN") for p in report)
    return cfg, report, prelim, log


# ======================================================================================
# S1  geometry
# ======================================================================================
def _lib(x):
    return math if isinstance(x, (float, int)) else np


@dataclass(frozen=True)
class Geometry:
    bore_m: float
    stroke_m: float
    cr: float
    rod_ratio: float

    @property
    def a_m(self):
        return self.stroke_m / 2.0

    @property
    def Ap_m2(self):
        return math.pi / 4.0 * self.bore_m ** 2

    @property
    def Vd_m3(self):
        return self.Ap_m2 * self.stroke_m

    @property
    def Vc_m3(self):
        return self.Vd_m3 / (self.cr - 1.0)

    def V(self, t):
        L = _lib(t)
        s, c, R = L.sin(t), L.cos(t), self.rod_ratio
        return self.Vc_m3 + self.Ap_m2 * self.a_m * ((1.0 - c) + R - L.sqrt(R * R - s * s))

    def dV(self, t):
        L = _lib(t)
        s, c, R = L.sin(t), L.cos(t), self.rod_ratio
        return self.Ap_m2 * self.a_m * (s + s * c / L.sqrt(R * R - s * s))

    def A(self, t):
        """crown + head + exposed liner (spec S1)"""
        return 2.0 * self.Ap_m2 + math.pi * self.bore_m * self.V(t) / self.Ap_m2


def build_geometry(cfg: Config) -> Geometry:
    return Geometry(cfg.get("bore_m"), cfg.get("stroke_m"), cfg.get("cr"), cfg.get("rod_ratio"))


# ======================================================================================
# S2  valve timing window
# ======================================================================================
@dataclass(frozen=True)
class Window:
    theta_start: float
    theta_end: float
    window: float
    V_ivc: float
    cr_eff: float
    trapped_share: float


def valve_timing_window(cfg: Config, geom: Geometry) -> Window:
    th0 = -math.pi + cfg.get("ivc_abdc_rad")
    th1 = math.pi - cfg.get("evo_bbdc_rad")
    v_ivc = float(geom.V(th0))
    cr_eff = v_ivc / geom.Vc_m3
    if not cr_eff < geom.cr:
        raise ConfigError(f"cr_eff {cr_eff:.3f} is not below cr {geom.cr}")
    return Window(th0, th1, th1 - th0, v_ivc, cr_eff, v_ivc / (geom.Vd_m3 + geom.Vc_m3))
    # IVO / EVC are reporting-only in the spec and no values are given: not implemented


# ======================================================================================
# S3  fuel properties
# ======================================================================================
@dataclass(frozen=True)
class FuelProps:
    name: str
    ethanol_x: float
    lhv_Jkg: float
    afr_stoich: float
    density_kgm3: float | None
    octane: float
    wiebe_a: float
    wiebe_m: float
    burn_dur_rad: float
    eta_comb: float
    gaseous: bool
    molar_mass_kgmol: float | None = None
    air_mol_per_fuel_mol: float | None = None
    provenance: dict = field(default_factory=dict)


_FUEL_KEYS = ("lhv_Jkg", "afr_stoich", "octane", "wiebe_a", "wiebe_m", "burn_dur_rad", "eta_comb")


def _base_set(cfg, f):
    d = {k: cfg.get(f"{f}.{k}") for k in _FUEL_KEYS}
    d["density_kgm3"] = cfg.get(f"{f}.density_kgm3") if cfg.has(f"{f}.density_kgm3") else None
    d["prov"] = {k: cfg.param(f"{f}.{k}").status for k in _FUEL_KEYS}
    return d


def build_fuel(cfg: Config, fuel: str) -> FuelProps:
    """fuel: 'gasoline', 'ethanol', 'cng' or 'blend' (ethanol volume fraction from the config)."""
    fuel = fuel.lower()
    if fuel in ("gasoline", "ethanol"):
        b = _base_set(cfg, fuel)
        prov = b.pop("prov")
        return FuelProps(fuel, 1.0 if fuel == "ethanol" else 0.0, gaseous=False,
                         provenance=prov, **b)
    if fuel == "cng":
        b = _base_set(cfg, "cng")
        prov = b.pop("prov")
        return FuelProps("cng", 0.0, gaseous=True,
                         molar_mass_kgmol=cfg.get("cng.molar_mass_kgmol"),
                         air_mol_per_fuel_mol=cfg.get("cng.air_mol_per_fuel_mol"),
                         provenance=prov, **b)
    if fuel != "blend":
        raise ConfigError(f"unknown fuel '{fuel}'")
    x = cfg.get("ethanol_vol_frac")
    g, e = _base_set(cfg, "gasoline"), _base_set(cfg, "ethanol")
    rho_g, rho_e = g["density_kgm3"], e["density_kgm3"]
    w = x * rho_e / (x * rho_e + (1.0 - x) * rho_g)                 # mass fraction
    lhv = w * e["lhv_Jkg"] + (1.0 - w) * g["lhv_Jkg"]
    prov = {"lhv_Jkg": "COMPUTED(mass-weighted)", "afr_stoich": "COMPUTED(mass-weighted)",
            "density_kgm3": "COMPUTED(volume-weighted)"}
    if cfg.has("blend_lhv_override_Jkg"):                           # digitised from paper Fig. 1
        lhv = cfg.get("blend_lhv_override_Jkg")
        prov["lhv_Jkg"] = cfg.param("blend_lhv_override_Jkg").status + "(override)"

    def lerp(k):                                                    # volume-fraction weighting
        return (1.0 - x) * g[k] + x * e[k]
    for k in ("octane", "wiebe_a", "wiebe_m", "burn_dur_rad", "eta_comb"):
        prov[k] = "APPROXIMATE(interpolated, calibration item)"
    return FuelProps(
        "blend", x, lhv_Jkg=lhv,
        afr_stoich=w * e["afr_stoich"] + (1.0 - w) * g["afr_stoich"],
        density_kgm3=x * rho_e + (1.0 - x) * rho_g,
        octane=lerp("octane"), wiebe_a=lerp("wiebe_a"), wiebe_m=lerp("wiebe_m"),
        burn_dur_rad=lerp("burn_dur_rad"), eta_comb=lerp("eta_comb"),
        gaseous=False, provenance=prov)


# ======================================================================================
# S4  charge preparation
# ======================================================================================
@dataclass(frozen=True)
class Charge:
    m_air: float
    m_fuel: float
    m_total: float
    p_ivc_Pa: float
    t_ivc_K: float


def prepare_charge(cfg: Config, fuel: FuelProps, win: Window) -> Charge:
    p, T, phi = cfg.get("p_ivc_Pa"), cfg.get("t_ivc_K"), cfg.get("phi")
    if not fuel.gaseous:
        m_air = p * win.V_ivc / (cfg.get("r_air_JkgK") * T)
        m_fuel = m_air * phi / fuel.afr_stoich
    else:
        n_total = p * win.V_ivc / (cfg.get("r_univ_JmolK") * T)
        ratio = phi / fuel.air_mol_per_fuel_mol                     # n_fuel / n_air
        n_air = n_total / (1.0 + ratio)
        m_air = n_air * cfg.get("m_air_molar_kgmol")
        m_fuel = ratio * n_air * fuel.molar_mass_kgmol
    return Charge(m_air, m_fuel, m_air + m_fuel, p, T)


# ======================================================================================
# S5  combustion (Wiebe)
# ======================================================================================
def _clip01(x):
    return min(max(x, 0.0), 1.0) if isinstance(x, (float, int)) else np.clip(x, 0.0, 1.0)


@dataclass(frozen=True)
class Combustion:
    theta_0: float
    duration: float          # rad
    a: float
    m: float
    m_fuel: float
    lhv_Jkg: float
    eta_comb: float

    def xb(self, theta):
        L = _lib(theta)
        tau = _clip01((theta - self.theta_0) / self.duration)
        return 1.0 - L.exp(-self.a * tau ** (self.m + 1.0))

    def rate(self, theta):
        """dxb/dtheta, 1/rad; zero outside [theta_0, theta_0 + duration]"""
        L = _lib(theta)
        raw = (theta - self.theta_0) / self.duration
        tau = _clip01(raw)
        r = self.a * (self.m + 1.0) / self.duration * tau ** self.m * L.exp(-self.a * tau ** (self.m + 1.0))
        if isinstance(theta, (float, int)):
            return r if 0.0 <= raw <= 1.0 else 0.0
        return np.where((raw >= 0.0) & (raw <= 1.0), r, 0.0)

    def dQc(self, theta):
        """J per radian"""
        return self.m_fuel * self.lhv_Jkg * self.eta_comb * self.rate(theta)


def build_combustion(cfg: Config, fuel: FuelProps, charge: Charge, win: Window) -> Combustion:
    th_spark = -cfg.get("spark_btdc_rad")
    th0 = th_spark + cfg.get("flame_dev_rad")
    if th0 < win.theta_start:
        raise CombustionError("theta_0 is before theta_start (spark too early for the IVC window)")
    return Combustion(th0, fuel.burn_dur_rad, fuel.wiebe_a, fuel.wiebe_m,
                      charge.m_fuel, fuel.lhv_Jkg, fuel.eta_comb)


# ======================================================================================
# S6  wall heat transfer (Woschni, first version)
# ======================================================================================
@dataclass(frozen=True)
class WallModel:
    geom: Geometry
    N_rpm: float
    t_wall_K: float
    c_h: float
    vel_factor: float
    e_bore: float
    e_p: float
    e_T: float
    e_w: float

    @property
    def omega(self):
        return 2.0 * math.pi * self.N_rpm / _S_PER_MIN

    @property
    def Sp(self):
        return 2.0 * self.geom.stroke_m * self.N_rpm / _S_PER_MIN

    def dQw(self, theta, P_Pa, T_K):
        """J per radian. B in m, p in kPa, T in K, h in W/(m2 K)."""
        w = self.vel_factor * self.Sp
        h = (self.c_h * self.geom.bore_m ** self.e_bore * (P_Pa / _PA_PER_KPA) ** self.e_p
             * T_K ** self.e_T * w ** self.e_w)
        return h * self.geom.A(theta) * (T_K - self.t_wall_K) / self.omega


def wall_heat_rate(cfg: Config, geom: Geometry) -> WallModel:
    return WallModel(geom, cfg.get("N_rpm"), cfg.get("t_wall_K"), cfg.get("woschni_c_h"),
                     cfg.get("woschni_vel_factor"), cfg.get("woschni_exp_bore"),
                     cfg.get("woschni_exp_p"), cfg.get("woschni_exp_T"), cfg.get("woschni_exp_w"))


# ======================================================================================
# S7  cycle solver
# ======================================================================================
def solve_cycle(cfg: Config, geom: Geometry, win: Window, charge: Charge,
                comb: Combustion | None, wall: WallModel):
    """Pressure first, then zone temperatures. comb=None gives a motored cycle."""
    gu, gb, Rg = cfg.get("gamma_u"), cfg.get("gamma_b"), cfg.get("r_gas_JkgK")
    m_tot = charge.m_total
    log, closure = [], {}

    def dP_dtheta(theta, y):
        P = y[0]
        V, dV = geom.V(theta), geom.dV(theta)
        xb = comb.xb(theta) if comb else 0.0
        g = (1.0 - xb) * gu + xb * gb
        T = P * V / (m_tot * Rg)
        dQc = comb.dQc(theta) if comb else 0.0
        dQw = wall.dQw(theta, P, T)
        return [-g * P / V * dV + (g - 1.0) / V * (dQc - dQw)]

    n_out = int(math.ceil((win.theta_end - win.theta_start) / cfg.get("output_step_rad"))) + 1
    grid = np.linspace(win.theta_start, win.theta_end, n_out)
    sol = solve_ivp(dP_dtheta, (win.theta_start, win.theta_end), [charge.p_ivc_Pa],
                    method="RK45", t_eval=grid, max_step=cfg.get("solver_max_step_rad"),
                    rtol=cfg.get("solver_rtol"), atol=cfg.get("solver_atol_Pa"))
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    th, P = sol.t, sol.y[0]
    V = geom.V(th)
    xb = comb.xb(th) if comb else np.zeros_like(th)
    T_mean = P * V / (m_tot * Rg)

    # zone temperatures (after the pressure history is known)
    T_u = charge.t_ivc_K * (P / charge.p_ivc_Pa) ** ((gu - 1.0) / gu)
    m_b = xb * m_tot
    m_u = m_tot - m_b
    burned = xb > cfg.get("xb_min_for_tb")
    T_b_raw = T_u.copy()
    T_b_raw[burned] = (m_tot * T_mean[burned] - m_u[burned] * T_u[burned]) / m_b[burned]
    T_b = np.clip(T_b_raw, T_u, cfg.get("limit_tb_max_K"))
    clamped = np.flatnonzero(burned & (T_b != T_b_raw))
    clamp_log = [(float(th[i]), float(T_b_raw[i]), float(T_b[i])) for i in clamped]
    if clamp_log:
        log.append(f"CLAMP T_b clamped at {len(clamp_log)} of {int(burned.sum())} burned points "
                   f"(first at theta={math.degrees(clamp_log[0][0]):.1f} deg raw {clamp_log[0][1]:.0f} K)")
    log.append(f"INFO T_mean at start {T_mean[0]:.1f} K vs T_IVC {charge.t_ivc_K:.1f} K "
               f"(m_total R_gas vs P V mismatch, see handover notes)")

    # closure checks (log only)
    if comb:
        qc_arr = comb.dQc(th)
        qc = float(_trapezoid(qc_arr, th))
        qc_exp = comb.m_fuel * comb.lhv_Jkg * comb.eta_comb * float(xb[-1])
        closure["Qc_J"], closure["Qc_expected_J"] = qc, qc_exp
        err = abs(qc - qc_exp) / qc_exp if qc_exp else 0.0
        closure["Qc_rel_err"] = err
        if err > cfg.get("tol_qc_closure"):
            log.append(f"CLOSURE cumulative Qc differs from analytic by {err:.2e}")
        if xb[-1] < 0.99:
            log.append(f"WARN burn incomplete at EVO: xb={xb[-1]:.3f}")
        qw = float(_trapezoid(wall.dQw(th, P, T_mean), th))
        W = float(_trapezoid(P, V))
        g0 = (1 - xb[0]) * gu + xb[0] * gb
        g1 = (1 - xb[-1]) * gu + xb[-1] * gb
        dU = P[-1] * V[-1] / (g1 - 1.0) - P[0] * V[0] / (g0 - 1.0)
        drift = ((qc - qw - W) - dU) / qc
        closure.update({"Qw_J": qw, "W_J": W, "energy_drift": drift})
        if abs(drift) > cfg.get("tol_energy_drift"):
            log.append(f"CLOSURE energy drift {drift*100:.1f} % of Qc (gamma change neglected in the equation)")

    hist = {"theta": th, "P": P, "V": V, "xb": xb, "T_mean": T_mean, "T_u": T_u, "T_b": T_b,
            "T_b_clamp_log": clamp_log}
    return hist, closure, log


# ======================================================================================
# S8  performance metrics
# ======================================================================================
def compute_metrics(cfg: Config, geom: Geometry, charge: Charge, fuel: FuelProps,
                    hist: dict, motored: bool = False) -> dict:
    th, P, V = hist["theta"], hist["P"], hist["V"]
    N = cfg.get("N_rpm")
    i_pk = int(np.argmax(P))
    W_gross = float(_trapezoid(P, V))
    m = {"p_peak_Pa": float(P[i_pk]), "theta_p_peak_rad": float(th[i_pk]),
         "W_gross_J": W_gross, "IMEP_Pa": W_gross / geom.Vd_m3}
    if motored:
        return m

    eta_mech = cfg.get("eta_mech")
    W_brake = W_gross * eta_mech
    if W_brake <= 0.0:
        raise RuntimeError("non-positive brake work")
    P_brake = W_brake * N / (_S_PER_MIN * _REV_PER_CYCLE)
    q_fuel = charge.m_fuel * fuel.lhv_Jkg
    bte = W_brake / q_fuel
    mdot_h = charge.m_fuel * (N / (_S_PER_MIN * _REV_PER_CYCLE)) * _S_PER_HOUR
    bsfc = mdot_h * _G_PER_KG / (P_brake / _W_PER_KW)                 # g/kWh
    bte_chk = _MJ_PER_KWH / ((bsfc / _G_PER_KG) * (fuel.lhv_Jkg / _J_PER_MJ))
    if abs(bte_chk - bte) / bte > cfg.get("tol_bte_bsfc"):
        raise CrossCheckError(f"BTE {bte:.4f} vs 3.6/(BSFC*LHV) {bte_chk:.4f}")

    egt_K = float(hist["T_b"][-1]) * cfg.get("f_exh")
    xb = hist["xb"]
    ca50 = float(np.interp(0.5, xb, th)) if xb[-1] >= 0.5 else float("nan")
    dpdth = np.gradient(P, th)                                        # Pa per rad
    m.update({
        "W_brake_J": W_brake, "P_brake_W": P_brake,
        "torque_Nm": P_brake / (2.0 * math.pi * N / _S_PER_MIN),
        "BTE": bte, "mdot_fuel_kgh": mdot_h, "BSFC_gkWh": bsfc,
        "EGT_K": egt_K, "EGT_C": egt_K - cfg.get("k_to_c_offset"),
        "CA50_rad": ca50,
        "dp_dtheta_max_bar_per_deg": float(dpdth.max() * _RAD_PER_DEG / _PA_PER_BAR),
    })
    if cfg.get("knock_enabled"):                                      # optional, OPEN coefficients
        A = (cfg.get("knock_a_ms") * _S_PER_MS * (fuel.octane / 100.0) ** cfg.get("knock_on_exp"))
        tau = (A * (P / cfg.get("knock_p_ref_Pa")) ** (-cfg.get("knock_n"))
               * np.exp(cfg.get("knock_b_K") / hist["T_u"]))
        integral = float(_trapezoid(1.0 / tau, th)) / (2.0 * math.pi * N / _S_PER_MIN)
        m["knock_integral"], m["knock"] = integral, integral >= 1.0
    return m          # closed-cycle window only: pumping work excluded


# ======================================================================================
# single run (S1 to S8) and result container
# ======================================================================================
@dataclass
class RunResult:
    fuel: str
    inputs: dict
    metrics: dict
    history: dict
    closure: dict
    log: list
    params: dict                 # full parameter set with status tags
    parameter_report: list
    validated: bool
    untrusted_used: list
    status: str = "ok"
    reason: str = ""

    def row(self) -> dict:
        r = dict(self.inputs)
        r.update(self.metrics)
        r.update({"status": self.status, "reason": self.reason, "validated": self.validated,
                  "n_log_flags": len(self.log)})
        return r


def simulate(source, fuel: str = "gasoline", overrides: dict | None = None,
             motored: bool = False) -> RunResult:
    cfg, report, _, log = load_and_check_parameters(source, overrides)      # S0
    geom = build_geometry(cfg)                                              # S1
    win = valve_timing_window(cfg, geom)                                    # S2
    fp = build_fuel(cfg, fuel)                                              # S3
    charge = prepare_charge(cfg, fp, win)                                   # S4
    comb = None if motored else build_combustion(cfg, fp, charge, win)      # S5
    wall = wall_heat_rate(cfg, geom)                                        # S6
    hist, closure, slog = solve_cycle(cfg, geom, win, charge, comb, wall)   # S7
    metrics = compute_metrics(cfg, geom, charge, fp, hist, motored)         # S8
    inputs = {"fuel": fuel, "ethanol_x": fp.ethanol_x, "N_rpm": cfg.get("N_rpm"),
              "p_ivc_Pa": charge.p_ivc_Pa, "spark_btdc_deg": math.degrees(cfg.get("spark_btdc_rad")),
              "cr": geom.cr, "ivc_abdc_deg": math.degrees(cfg.get("ivc_abdc_rad")),
              "m_fuel_kg": charge.m_fuel, "cr_eff": win.cr_eff, "motored": motored}
    return RunResult(fuel, inputs, metrics, hist, closure, log + slog, cfg.snapshot(), report,
                     cfg.validated(), cfg.untrusted_used())


# ======================================================================================
# S9  sweep driver
# ======================================================================================
def run_sweep(source, fuels, speeds_rpm, loads_Pa, sparks_rad, crs=(None,),
              s10_accepted=False, out_dir=None):
    """fuels: list of (fuel, ethanol_fraction), e.g. [('gasoline', 0), ('cng', 0), ('blend', 0.05)].
    Returns (pandas DataFrame, run log list). A failed run is logged with its reason."""
    import pandas as pd
    cfg0 = source.fresh() if isinstance(source, Config) else load_config(source)
    n_cases = len(fuels) * len(speeds_rpm) * len(loads_Pa) * len(sparks_rad) * len(crs)
    limit = cfg0.peek("sweep_max_cases_before_s10")
    if n_cases > limit and not s10_accepted:
        raise RuntimeError(f"{n_cases} cases exceed the {int(limit)}-case limit: do not run a large "
                           "sweep until S10 is accepted (pass s10_accepted=True once it is)")
    rows, runlog = [], []
    for fuel, x in fuels:
        for N in speeds_rpm:
            for p in loads_Pa:
                for sp in sparks_rad:
                    for cr in crs:
                        ov = {"N_rpm": N, "p_ivc_Pa": p, "spark_btdc_rad": sp, "ethanol_vol_frac": x}
                        if cr is not None:
                            ov["cr"] = cr
                        tag = {"fuel": fuel, "ethanol_x": x, "N_rpm": N, "p_ivc_Pa": p,
                               "spark_btdc_deg": math.degrees(sp), "cr": cr}
                        try:                                   # guarded call
                            res = simulate(cfg0, fuel, ov)
                            rows.append(res.row())
                            runlog += [f"{tag}: {m}" for m in res.log]
                        except Exception as exc:               # never silently dropped
                            rows.append({**tag, "status": "FAILED", "reason": f"{type(exc).__name__}: {exc}",
                                         "validated": False})
                            runlog.append(f"{tag}: FAILED {type(exc).__name__}: {exc}")
    table = pd.DataFrame(rows)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "sweep_results.csv", index=False)
        (out / "parameter_report.json").write_text(json.dumps(parameter_report(cfg0), indent=1))
        (out / "run_log.txt").write_text("\n".join(runlog))
    return table, runlog


# ======================================================================================
# plausibility report (spec section 6) and demo
# ======================================================================================
def sanity_report(source, fuel="gasoline", overrides=None):
    base = source.fresh() if isinstance(source, Config) else load_config(source)
    fired = simulate(base, fuel, overrides)
    mot = simulate(base, fuel, overrides, motored=True)
    pk = base.peek
    items = [
        ("motored peak pressure [bar]", mot.metrics["p_peak_Pa"] / _PA_PER_BAR, "plaus_p_motored_Pa", 1 / _PA_PER_BAR),
        ("fired peak pressure [bar]", fired.metrics["p_peak_Pa"] / _PA_PER_BAR, "plaus_p_fired_Pa", 1 / _PA_PER_BAR),
        ("angle of peak pressure [deg ATDC]", math.degrees(fired.metrics["theta_p_peak_rad"]), "plaus_theta_pmax_rad", 1 / _RAD_PER_DEG),
        ("brake thermal efficiency [-]", fired.metrics["BTE"], "plaus_bte", 1.0),
        ("BSFC [g/kWh]", fired.metrics["BSFC_gkWh"], "plaus_bsfc_gkWh", 1.0),
        ("exhaust temperature [C]", fired.metrics["EGT_C"], "plaus_egt_C", 1.0),
    ]
    out = []
    for label, val, key, f in items:
        lo, hi = (b * f for b in base.param(key).bounds)
        out.append((label, val, lo, hi, lo <= val <= hi))
    return out, fired, mot


if __name__ == "__main__":
    cfg_path = Path(__file__).with_name("config_td201.json")
    rep, fired, mot = sanity_report(cfg_path)
    print(f"Gasoline sanity run, {fired.inputs['N_rpm']:.0f} rpm, WOT, "
          f"spark {fired.inputs['spark_btdc_deg']:.0f} deg BTDC   validated={fired.validated}")
    for label, val, lo, hi, ok in rep:
        print(f"  {label:36s} {val:9.3f}   expected {lo:7.2f} to {hi:7.2f}   {'OK' if ok else 'MISS'}")
    print("Log:")
    for line in fired.log:
        print("  ", line)
