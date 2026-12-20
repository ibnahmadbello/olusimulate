"""Section 5 verification checks (TD201 geometry, rod ratio 3.5). Run: python -m pytest -v"""
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import si_engine_sim as s

CFG = Path(__file__).with_name("config_td201.json")
DEG = math.pi / 180.0


@pytest.fixture()
def cfg():
    return s.load_config(CFG)


@pytest.fixture()
def geom(cfg):
    return s.build_geometry(cfg)


@pytest.fixture()
def win(cfg, geom):
    return s.valve_timing_window(cfg, geom)


# ---- S0 -------------------------------------------------------------------------------
def test_s0_displacement_flag_and_report(cfg):
    _, report, prelim, log = s.load_and_check_parameters(cfg)
    assert any("displacement" in l and "6.0 %" in l for l in log)
    assert prelim is False
    assert any(r["name"] == "disp_reported_m3" and r["status"] == "OPEN" for r in report)


def test_s0_bad_inputs_rejected(cfg):
    for bad in ({"phi": 1.6}, {"ivc_abdc_rad": math.radians(95)}, {"N_rpm": 0.0},
                {"ethanol_vol_frac": 1.5}):
        with pytest.raises(s.ConfigError):
            s.load_and_check_parameters(cfg, bad)


# ---- S1 -------------------------------------------------------------------------------
def test_s1_volumes_at_dead_centres(geom):
    assert geom.V(0.0) == pytest.approx(geom.Vc_m3, rel=1e-12)
    assert geom.V(math.pi) == pytest.approx(geom.Vc_m3 + geom.Vd_m3, rel=1e-12)
    assert geom.V(-math.pi) == pytest.approx(geom.Vc_m3 + geom.Vd_m3, rel=1e-12)


def test_s1_dV_zero_at_tdc_and_bdc(geom):
    scale = geom.Ap_m2 * geom.a_m
    for t in (0.0, math.pi, -math.pi):
        assert abs(geom.dV(t)) < 1e-12 * scale


def test_s1_analytic_dV_vs_numerical(geom):
    t = np.linspace(-math.pi, math.pi, 721)
    h = 1e-5
    num = (geom.V(t + h) - geom.V(t - h)) / (2 * h)
    ana = geom.dV(t)
    assert np.max(np.abs(num - ana)) / np.max(np.abs(ana)) < 1e-6


# ---- S2 -------------------------------------------------------------------------------
def test_s2_window(win):
    assert math.degrees(win.theta_start) == pytest.approx(-140.0)
    assert math.degrees(win.theta_end) == pytest.approx(135.0)
    assert math.degrees(win.window) == pytest.approx(275.0)
    assert win.cr_eff == pytest.approx(7.85, abs=0.01)
    assert win.trapped_share == pytest.approx(0.923, abs=0.001)
    assert win.V_ivc == pytest.approx(217.4e-6, rel=1e-3)


# ---- S3 -------------------------------------------------------------------------------
def test_s3_endpoints_equal_base_sets(cfg):
    g, e = s.build_fuel(cfg, "gasoline"), s.build_fuel(cfg, "ethanol")
    for x, base in ((0.0, g), (1.0, e)):
        b = s.build_fuel(cfg.with_overrides({"ethanol_vol_frac": x}), "blend")
        for k in ("lhv_Jkg", "afr_stoich", "density_kgm3", "octane", "wiebe_a", "wiebe_m",
                  "burn_dur_rad", "eta_comb"):
            assert getattr(b, k) == pytest.approx(getattr(base, k), rel=1e-12)


def test_s3_e10(cfg):
    f = s.build_fuel(cfg.with_overrides({"ethanol_vol_frac": 0.10}), "blend")
    w = 0.1 * 787.6 / (0.1 * 787.6 + 0.9 * 750.0)
    assert w == pytest.approx(0.1045, abs=1e-4)
    assert f.lhv_Jkg / 1e6 == pytest.approx(42.2, abs=0.05)


# ---- S4 -------------------------------------------------------------------------------
def test_s4_charge(cfg, win):
    ch = s.prepare_charge(cfg, s.build_fuel(cfg, "gasoline"), win)
    assert ch.m_air == pytest.approx(2.30e-4, rel=5e-3)
    assert ch.m_fuel == pytest.approx(1.56e-5, rel=5e-3)


def test_s4_cng_gas_displaces_air(cfg, win):
    liq = s.prepare_charge(cfg, s.build_fuel(cfg, "gasoline"), win)
    cng = s.prepare_charge(cfg, s.build_fuel(cfg, "cng"), win)
    assert cng.m_air < liq.m_air
    assert cng.m_fuel / cng.m_air == pytest.approx(0.016043 / 0.02897 / 9.52, rel=1e-9)


# ---- S5 -------------------------------------------------------------------------------
def _comb(cfg, win):
    fp = s.build_fuel(cfg, "gasoline")
    ch = s.prepare_charge(cfg, fp, win)
    return s.build_combustion(cfg, fp, ch, win)


def test_s5_wiebe(cfg, win):
    c = _comb(cfg, win)
    assert c.xb(c.theta_0 - 0.1) == 0.0
    assert c.xb(c.theta_0 + c.duration) == pytest.approx(1 - math.exp(-5), abs=1e-12)
    assert c.xb(c.theta_0 + c.duration) == pytest.approx(0.993, abs=5e-4)
    th = np.linspace(c.theta_0, c.theta_0 + c.duration, 20001)
    q = np.trapezoid(c.dQc(th), th)
    assert q == pytest.approx(c.m_fuel * c.lhv_Jkg * c.eta_comb * c.xb(th[-1]), rel=1e-6)


def test_s5_theta0_before_start_raises(cfg, geom, win):
    c2 = cfg.with_overrides({"spark_btdc_rad": math.radians(170)})
    fp = s.build_fuel(c2, "gasoline")
    with pytest.raises(s.CombustionError):
        s.build_combustion(c2, fp, s.prepare_charge(c2, fp, win), win)


# ---- S7: unit consistency ------------------------------------------------------------
def test_s7_degrees_by_hand_matches_radian_run(cfg):
    """Independent re-implementation with theta in DEGREES and every per-degree quantity
    converted by hand; the pressure trace must match the radian solver."""
    res = s.simulate(cfg, "gasoline")
    B, S, R = 0.070, 0.054, 3.5
    a, Ap = S / 2, math.pi / 4 * B * B
    Vc = Ap * S / 7.5
    N = 2400.0
    spark_deg, fd_deg, dur_deg = 25.0, 10.0, 60.0
    th0 = -spark_deg + fd_deg
    mf, lhv, eta = res.inputs["m_fuel_kg"], 44.0e6, 0.965
    m_tot = res.inputs["m_fuel_kg"] * (1 + 14.7)
    Sp = 2 * S * N / 60
    deg_per_s = 6.0 * N                                   # omega in deg/s

    def V(d):
        t = d * DEG
        return Vc + Ap * a * ((1 - math.cos(t)) + R - math.sqrt(R * R - math.sin(t) ** 2))

    def dVdd(d):
        t = d * DEG
        return Ap * a * (math.sin(t) + math.sin(t) * math.cos(t) / math.sqrt(R * R - math.sin(t) ** 2)) * DEG

    def rhs(d, y):
        P = y[0]
        v = V(d)
        tau = min(max((d - th0) / dur_deg, 0.0), 1.0)
        xb = 1 - math.exp(-5 * tau ** 3)
        inside = 0.0 <= (d - th0) / dur_deg <= 1.0
        rate_deg = 5 * 3 / dur_deg * tau ** 2 * math.exp(-5 * tau ** 3) if inside else 0.0   # 1/deg
        dQc_deg = mf * lhv * eta * rate_deg                                                 # J/deg
        g = (1 - xb) * 1.35 + xb * 1.27
        T = P * v / (m_tot * 287.0)
        h = 3.26 * B ** -0.2 * (P / 1e3) ** 0.8 * T ** -0.55 * (2.28 * Sp) ** 0.8
        A = 2 * Ap + math.pi * B * v / Ap
        dQw_deg = h * A * (T - 480.0) / deg_per_s                                           # J/deg
        return [-g * P / v * dVdd(d) + (g - 1) / v * (dQc_deg - dQw_deg)]

    d0, d1 = -140.0, 135.0
    sol = solve_ivp(rhs, (d0, d1), [1.0e5], t_eval=np.degrees(res.history["theta"]),
                    rtol=1e-9, atol=1e-3, max_step=0.25)
    P_ref = sol.y[0]
    assert np.max(np.abs(P_ref - res.history["P"])) / res.history["P"].max() < 5e-4


# ---- S8 -------------------------------------------------------------------------------
def test_s8_bte_bsfc_cross_check(cfg):
    m = s.simulate(cfg, "gasoline").metrics
    bte = 3.6 / ((m["BSFC_gkWh"] / 1000) * 44.0)
    assert bte == pytest.approx(m["BTE"], rel=5e-3)


def test_s8_cross_check_aborts_on_tight_tolerance(cfg):
    # a negative tolerance can never be met: the run must abort, not continue
    with pytest.raises(s.CrossCheckError):
        s.simulate(cfg, "gasoline", {"tol_bte_bsfc": -1.0})


# ---- run-level guards -----------------------------------------------------------------
def test_validated_flag_false_with_open_or_placeholder(cfg):
    r = s.simulate(cfg, "gasoline")
    assert r.validated is False
    assert "gasoline.lhv_Jkg" in r.untrusted_used and "t_wall_K" in r.untrusted_used


def test_validated_true_when_all_used_params_trusted(cfg):
    ov = {n: (cfg.peek(n), "ASSUMED") for n in cfg.names()
          if cfg.param(n).status in ("PLACEHOLDER", "OPEN")}
    assert s.simulate(cfg, "gasoline", ov).validated is True


def test_motored_peak_in_range(cfg):
    p = s.simulate(cfg, "gasoline", motored=True).metrics["p_peak_Pa"] / 1e5
    assert 14.0 <= p <= 17.0


def test_sweep_guard_and_failure_logging(cfg):
    with pytest.raises(RuntimeError):                     # large sweep before S10
        s.run_sweep(cfg, [("gasoline", 0)] * 30, [2400], [1e5], [math.radians(25)])
    tab, log = s.run_sweep(cfg, [("gasoline", 0)], [2400], [1e5],
                           [math.radians(25), math.radians(175)])   # second case must fail
    assert list(tab["status"]) == ["ok", "FAILED"]
    assert any("FAILED" in l for l in log)


def test_ethanol_blend_and_cng_run(cfg):
    for fuel, x in (("blend", 0.1), ("cng", 0.0), ("ethanol", 0.0)):
        r = s.simulate(cfg, fuel, {"ethanol_vol_frac": x})
        assert r.metrics["BSFC_gkWh"] > 0
    g = s.simulate(cfg, "gasoline").metrics
    c = s.simulate(cfg, "cng").metrics
    assert c["P_brake_W"] < g["P_brake_W"]               # gas displaces air: lower power
