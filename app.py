"""Engine Cycle Simulator - Streamlit front end.   Start with:  streamlit run app.py"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import si_engine_sim as s

CFG_PATH = str(Path(__file__).with_name("config_td201.json"))
BASE = s.load_config(CFG_PATH)
RAD = math.pi / 180.0
SPEEDS = [2000, 2200, 2400, 2600, 2800]
FUEL_CHOICES = {"Gasoline": "gasoline", "Gasoline + ethanol blend": "blend",
                "Natural gas (CNG)": "cng", "Pure ethanol": "ethanol"}

st.set_page_config(page_title="Engine Cycle Simulator", page_icon="⚙️", layout="wide")


# ------------------------------------------------------------------ defaults and reset
def _d(name, unit_factor=1.0):
    return BASE.peek(name) / unit_factor


DEFAULTS = {
    "fuel_label": "Gasoline", "ethanol_pct": 10, "speed": 2400,
    "p_ivc_bar": _d("p_ivc_Pa", 1e5), "spark_deg": round(_d("spark_btdc_rad", RAD)),
    "phi": _d("phi"), "cr": _d("cr"), "ivc_deg": round(_d("ivc_abdc_rad", RAD)),
    "evo_deg": round(_d("evo_bbdc_rad", RAD)), "t_ivc": _d("t_ivc_K"),
    "burn_shift_deg": 0, "eta_comb": _d("gasoline.eta_comb"), "wiebe_a": _d("gasoline.wiebe_a"),
    "wiebe_m": _d("gasoline.wiebe_m"), "flame_dev_deg": round(_d("flame_dev_rad", RAD)),
    "t_wall": _d("t_wall_K"), "eta_mech": _d("eta_mech"), "f_exh": _d("f_exh"),
    "heat_loss_mult": 1.0, "gamma_u": _d("gamma_u"), "gamma_b": _d("gamma_b"),
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_all():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


# ------------------------------------------------------------------ sidebar
ss = st.session_state
with st.sidebar:
    st.title("⚙️ Settings")
    st.button("↩️ Reset everything to defaults", on_click=reset_all)

    st.subheader("1. Fuel")
    st.selectbox("Fuel", list(FUEL_CHOICES), key="fuel_label")
    if FUEL_CHOICES[ss.fuel_label] == "blend":
        st.slider("Ethanol in the gasoline (%)", 0, 12, key="ethanol_pct",
                  help="0 % is plain gasoline (E0), 12 % is E12. The study covers 0 to 12 %.")

    st.subheader("2. How the engine is run")
    st.slider("Engine speed (rpm)", 2000, 2800, step=200, key="speed")
    st.slider("Intake pressure (bar)", 0.40, 1.10, step=0.05, key="p_ivc_bar",
              help="About 1.0 bar means throttle fully open. Lower values mean the throttle is partly closed (less load).")
    st.slider("Spark timing (° before top dead centre)", 0, 45, key="spark_deg",
              help="How early the spark fires. Too early or too late lowers power and efficiency.")
    st.slider("Air-fuel mixture (equivalence ratio)", 0.6, 1.4, step=0.05, key="phi",
              help="1.0 = chemically ideal. Below 1 = lean (less fuel). Above 1 = rich (more fuel). Note: the model assumes all the fuel still burns when rich, so rich results are optimistic.")

    with st.expander("3. Engine design and valve timing"):
        st.slider("Compression ratio", 6.0, 12.0, step=0.1, key="cr",
                  help="Study engine: 8.5")
        st.slider("Intake valve closes (° after bottom dead centre)", 30, 60, key="ivc_deg",
                  help="Assumed value: 40°. Not yet confirmed from the engine manual.")
        st.slider("Exhaust valve opens (° before bottom dead centre)", 40, 60, key="evo_deg",
                  help="Assumed value: 45°. Not yet confirmed from the engine manual.")
        st.slider("Intake air temperature (K)", 290, 380, key="t_ivc")

    with st.expander("4. Advanced model settings (for engineers)"):
        st.caption("These values are temporary and open to changes in the model. "
                   "Changing them is how the model is tuned to measured data.")
        st.slider("Burn duration change (° vs. default)", -15, 15, key="burn_shift_deg",
                  help="Default is about 60° for gasoline. Longer burn = slower, softer combustion.")
        st.slider("Flame development delay (°)", 5, 20, key="flame_dev_deg",
                  help="Crank angle between the spark and the start of the main burn.")
        st.slider("Combustion efficiency", 0.90, 1.00, step=0.005, key="eta_comb",
                  help="Share of the fuel energy that is actually released.")
        st.slider("Burn shape: Wiebe a", 3.0, 8.0, step=0.5, key="wiebe_a")
        st.slider("Burn shape: Wiebe m", 0.5, 4.0, step=0.1, key="wiebe_m")
        st.slider("Cylinder wall temperature (K)", 451, 650, key="t_wall",
                  help="Above 450 K for an air-cooled engine.")
        st.slider("Heat-loss strength (× default)", 0.25, 3.0, step=0.05, key="heat_loss_mult",
                  help="Multiplies the wall heat-transfer coefficient.")
        st.slider("Mechanical efficiency", 0.70, 0.95, step=0.01, key="eta_mech",
                  help="Share of indicated work that reaches the shaft (friction losses).")
        st.slider("Exhaust temperature factor", 0.70, 1.10, step=0.01, key="f_exh",
                  help="Scales the model's burned-gas temperature to estimate exhaust temperature.")
        st.slider("Gas heat-capacity ratio, unburned (γ)", 1.25, 1.45, step=0.01, key="gamma_u")
        st.slider("Gas heat-capacity ratio, burned (γ)", 1.15, 1.35, step=0.01, key="gamma_b")


# ------------------------------------------------------------------ build model inputs
def build_overrides(speed_rpm):
    fuel = FUEL_CHOICES[ss.fuel_label]
    ov = {
        "N_rpm": float(speed_rpm),
        "p_ivc_Pa": ss.p_ivc_bar * 1e5,
        "spark_btdc_rad": ss.spark_deg * RAD,
        "phi": ss.phi, "cr": ss.cr,
        "ivc_abdc_rad": ss.ivc_deg * RAD, "evo_bbdc_rad": ss.evo_deg * RAD,
        "t_ivc_K": ss.t_ivc, "flame_dev_rad": ss.flame_dev_deg * RAD,
        "t_wall_K": ss.t_wall, "eta_mech": ss.eta_mech, "f_exh": ss.f_exh,
        "gamma_u": ss.gamma_u, "gamma_b": ss.gamma_b,
        "woschni_c_h": BASE.peek("woschni_c_h") * ss.heat_loss_mult,
        "ethanol_vol_frac": ss.ethanol_pct / 100.0 if fuel == "blend" else 0.0,
    }
    used = {"gasoline": ["gasoline"], "ethanol": ["ethanol"], "cng": ["cng"],
            "blend": ["gasoline", "ethanol"]}[fuel]
    for f in used:
        ov[f"{f}.eta_comb"] = ss.eta_comb
        ov[f"{f}.wiebe_a"] = ss.wiebe_a
        ov[f"{f}.wiebe_m"] = ss.wiebe_m
        ov[f"{f}.burn_dur_rad"] = BASE.peek(f"{f}.burn_dur_rad") + ss.burn_shift_deg * RAD
    return fuel, ov


@st.cache_data(show_spinner=False)
def run_case(fuel, ov_items, motored=False):
    return s.simulate(CFG_PATH, fuel, dict(ov_items), motored=motored)


def run(fuel, ov, motored=False):
    return run_case(fuel, tuple(sorted(ov.items())), motored)


fuel, ov = build_overrides(ss.speed)

# ------------------------------------------------------------------ main page
st.title("Engine Cycle Simulator")
st.caption("Change the settings on the left. Everything on this page updates automatically.")

try:
    res = run(fuel, ov)
    mot = run(fuel, ov, True)
except s.CombustionError:
    st.error("The spark fires too early for this valve timing. Reduce **Spark timing** "
             "or increase **Flame development delay**.")
    st.stop()
except s.ConfigError as e:
    st.error(f"One of the settings is not allowed: {e}")
    st.stop()
except Exception as e:
    st.error(f"The simulation could not finish with these settings ({type(e).__name__}: {e}). "
             "Try moving the spark timing or the advanced settings closer to their defaults, "
             "or press **Reset everything to defaults**.")
    st.stop()

m, h = res.metrics, res.history
th_deg = np.degrees(h["theta"])

if res.validated:
    st.success("All inputs used in this run are confirmed or reasonable assumptions.")
else:
    st.warning("**Unvalidated results.** Some inputs are placeholders or still-open engineering "
               "decisions, so use these numbers to see trends, not as exact predictions. "
               "Details are in the *Inputs & checks* tab.")

c = st.columns(5)
c[0].metric("Brake power", f"{m['P_brake_W']/1e3:.2f} kW")
c[1].metric("Torque", f"{m['torque_Nm']:.1f} N·m")
c[2].metric("Thermal efficiency", f"{m['BTE']*100:.1f} %")
c[3].metric("Fuel use (BSFC)", f"{m['BSFC_gkWh']:.0f} g/kWh")
c[4].metric("Exhaust temperature", f"{m['EGT_C']:.0f} °C")
c = st.columns(5)
c[0].metric("Peak pressure", f"{m['p_peak_Pa']/1e5:.1f} bar")
c[1].metric("Peak pressure at", f"{math.degrees(m['theta_p_peak_rad']):.1f}° after TDC")
c[2].metric("50 % of fuel burned at", f"{math.degrees(m['CA50_rad']):.1f}° after TDC")
c[3].metric("Max pressure rise", f"{m['dp_dtheta_max_bar_per_deg']:.2f} bar/°")
c[4].metric("Mean effective pressure", f"{m['IMEP_Pa']/1e5:.1f} bar")

tabs = st.tabs(["📈 Pressure", "🌡️ Temperatures", "🔥 Combustion", "📊 Speed sweep",
                "⛽ Compare fuels", "📋 Inputs & checks", "💾 Download"])


def show(fig):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")


# ---- Pressure
with tabs[0]:
    st.markdown("How hard the gas pushes on the piston through the cycle. "
                "The dashed line is the same engine turned over **without fuel** (no combustion).")
    fig = go.Figure()
    fig.add_scatter(x=th_deg, y=h["P"] / 1e5, name="With combustion", line=dict(width=3))
    fig.add_scatter(x=np.degrees(mot.history["theta"]), y=mot.history["P"] / 1e5,
                    name="No combustion (motored)", line=dict(dash="dash"))
    fig.add_vline(x=-ss.spark_deg, line_dash="dot", annotation_text="Spark")
    fig.add_vline(x=0, line_color="gray", line_width=1, annotation_text="TDC")
    fig.update_layout(title="Cylinder pressure", xaxis_title="Crank angle (° from top dead centre)",
                      yaxis_title="Pressure (bar)")
    show(fig)
    st.markdown("**Pressure vs. volume** (the area inside the loop is the work done)")
    pv = go.Figure()
    pv.add_scatter(x=h["V"] * 1e6, y=h["P"] / 1e5, name="With combustion", line=dict(width=3))
    pv.add_scatter(x=mot.history["V"] * 1e6, y=mot.history["P"] / 1e5, name="Motored", line=dict(dash="dash"))
    pv.update_xaxes(type="log", title="Cylinder volume (cm³)")
    pv.update_yaxes(type="log", title="Pressure (bar)")
    show(pv)

# ---- Temperatures
with tabs[1]:
    st.markdown("Average gas temperature, plus the unburned and burned gas separately.")
    fig = go.Figure()
    fig.add_scatter(x=th_deg, y=h["T_mean"], name="Average gas", line=dict(width=3))
    fig.add_scatter(x=th_deg, y=h["T_u"], name="Unburned gas")
    fig.add_scatter(x=th_deg, y=h["T_b"], name="Burned gas")
    fig.add_vline(x=-ss.spark_deg, line_dash="dot", annotation_text="Spark")
    fig.update_layout(title="Gas temperatures", xaxis_title="Crank angle (° from top dead centre)",
                      yaxis_title="Temperature (K)")
    show(fig)
    n_cl = len(h["T_b_clamp_log"])
    if n_cl:
        st.caption(f"The burned-gas temperature is unreliable very early in the burn (when almost nothing "
                   f"has burned yet); {n_cl} such points were limited to a sensible range.")

# ---- Combustion
with tabs[2]:
    st.markdown("How much of the fuel has burned, and how fast energy is released.")
    dxb = np.gradient(h["xb"], h["theta"])                       # burn rate per rad
    q_eff = res.closure["Qc_expected_J"] / h["xb"][-1]           # fuel energy x combustion efficiency, J
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=th_deg, y=h["xb"] * 100, name="Fuel burned (%)", line=dict(width=3), secondary_y=False)
    fig.add_scatter(x=th_deg, y=q_eff * dxb * RAD, name="Heat release (J/°)", secondary_y=True)
    fig.add_vline(x=-ss.spark_deg, line_dash="dot", annotation_text="Spark")
    fig.update_xaxes(title="Crank angle (° from top dead centre)", range=[-60, 90])
    fig.update_yaxes(title="Fuel burned (%)", secondary_y=False)
    fig.update_yaxes(title="Heat release rate (J per degree)", secondary_y=True)
    fig.update_layout(title="Combustion")
    show(fig)

# ---- Speed sweep
with tabs[3]:
    st.markdown("Runs the engine at every speed from 2000 to 2800 rpm with your other settings.")
    if st.toggle("Calculate speed sweep (a few seconds)", key="do_sweep"):
        rows = []
        with st.spinner("Calculating..."):
            for N in SPEEDS:
                f2, ov2 = build_overrides(N)
                try:
                    r2 = run(f2, ov2).metrics
                    rows.append({"Speed (rpm)": N, "Power (kW)": r2["P_brake_W"] / 1e3,
                                 "Torque (N·m)": r2["torque_Nm"], "BSFC (g/kWh)": r2["BSFC_gkWh"],
                                 "Efficiency (%)": r2["BTE"] * 100, "Exhaust temp (°C)": r2["EGT_C"]})
                except Exception:
                    pass
        if rows:
            df = pd.DataFrame(rows)
            fig = make_subplots(rows=2, cols=2, subplot_titles=("Power (kW)", "Torque (N·m)",
                                                                "Fuel use BSFC (g/kWh)", "Exhaust temperature (°C)"))
            for (r_, c_), col in zip([(1, 1), (1, 2), (2, 1), (2, 2)],
                                     ["Power (kW)", "Torque (N·m)", "BSFC (g/kWh)", "Exhaust temp (°C)"]):
                fig.add_scatter(x=df["Speed (rpm)"], y=df[col], mode="lines+markers", row=r_, col=c_, showlegend=False)
            fig.update_xaxes(title="Speed (rpm)")
            fig.update_layout(height=600)
            show(fig)
            st.dataframe(df.round(2), hide_index=True, width="stretch")
        else:
            st.info("None of the speeds could be calculated with these settings.")

# ---- Compare fuels
with tabs[4]:
    st.markdown(f"Compares fuels at **{ss.speed} rpm** with your other settings.")
    if st.toggle("Calculate fuel comparison (a few seconds)", key="do_cmp"):
        cases = [("Gasoline", "gasoline", 0.0), ("E6 blend", "blend", 0.06),
                 ("E12 blend", "blend", 0.12), ("CNG", "cng", 0.0)]
        rows = []
        with st.spinner("Calculating..."):
            for label, f2, x in cases:
                _, ov2 = build_overrides(ss.speed)
                ov2["ethanol_vol_frac"] = x
                # re-apply the tuning sliders to the fuels used in this case
                for k in ("eta_comb", "wiebe_a", "wiebe_m"):
                    for fk in (["gasoline", "ethanol"] if f2 == "blend" else [f2]):
                        ov2[f"{fk}.{k}"] = getattr(ss, k)
                for fk in (["gasoline", "ethanol"] if f2 == "blend" else [f2]):
                    ov2[f"{fk}.burn_dur_rad"] = BASE.peek(f"{fk}.burn_dur_rad") + ss.burn_shift_deg * RAD
                try:
                    r2 = run(f2, ov2).metrics
                    rows.append({"Fuel": label, "Power (kW)": r2["P_brake_W"] / 1e3,
                                 "BSFC (g/kWh)": r2["BSFC_gkWh"], "Efficiency (%)": r2["BTE"] * 100,
                                 "Exhaust temp (°C)": r2["EGT_C"], "Peak pressure (bar)": r2["p_peak_Pa"] / 1e5})
                except Exception:
                    pass
        if rows:
            df = pd.DataFrame(rows)
            cols = ["Power (kW)", "BSFC (g/kWh)", "Efficiency (%)", "Exhaust temp (°C)"]
            fig = make_subplots(rows=1, cols=4, subplot_titles=cols)
            for i, col in enumerate(cols, 1):
                fig.add_bar(x=df["Fuel"], y=df[col], row=1, col=i, showlegend=False)
            fig.update_layout(height=380)
            show(fig)
            st.dataframe(df.round(2), hide_index=True, width="stretch")
            st.caption("Expected trends: CNG gives lower power (gas takes up air space) and slightly higher "
                       "efficiency. Blend properties are interpolated and still placeholders.")

# ---- Inputs and checks
with tabs[5]:
    st.subheader("Typical-range check")
    st.caption("Typical values for a gasoline engine at 2400 rpm, wide open throttle. "
               "A miss means a model setting probably needs tuning, not that the app is broken.")
    ranges = [("Motored peak pressure (bar)", mot.metrics["p_peak_Pa"] / 1e5, "plaus_p_motored_Pa", 1e-5),
              ("Fired peak pressure (bar)", m["p_peak_Pa"] / 1e5, "plaus_p_fired_Pa", 1e-5),
              ("Peak-pressure angle (° after TDC)", math.degrees(m["theta_p_peak_rad"]), "plaus_theta_pmax_rad", 1 / RAD),
              ("Thermal efficiency", m["BTE"], "plaus_bte", 1.0),
              ("BSFC (g/kWh)", m["BSFC_gkWh"], "plaus_bsfc_gkWh", 1.0),
              ("Exhaust temperature (°C)", m["EGT_C"], "plaus_egt_C", 1.0)]
    tbl = []
    for label, v, key, f in ranges:
        lo, hi = (b * f for b in BASE.param(key).bounds)
        tbl.append({"Quantity": label, "Your result": round(v, 3), "Typical range": f"{lo:.2f} to {hi:.2f}",
                    "": "✅ inside" if lo <= v <= hi else "⚠️ outside"})
    st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")

    st.subheader("Notes from this run")
    if res.log:
        for line in res.log:
            st.write("• " + line)
    else:
        st.write("No warnings.")

    st.subheader("Inputs that are not confirmed")
    st.caption("Only inputs actually used in this run are listed. These are why results are marked unvalidated.")
    nc = [{"Input": n, "Status": res.params[n]["status"], "Source": res.params[n]["source"]}
          for n in res.untrusted_used]
    st.dataframe(pd.DataFrame(nc), hide_index=True, width="stretch")

# ---- Download
with tabs[6]:
    trace = pd.DataFrame({"crank_angle_deg_from_TDC": th_deg, "pressure_bar": h["P"] / 1e5,
                          "volume_cm3": h["V"] * 1e6, "fraction_burned": h["xb"],
                          "T_mean_K": h["T_mean"], "T_unburned_K": h["T_u"], "T_burned_K": h["T_b"]})
    summary = pd.DataFrame([{**res.inputs, **m, "validated": res.validated}]).T.reset_index()
    summary.columns = ["quantity", "value"]
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Pressure and temperature trace (CSV)", trace.to_csv(index=False),
                       "cycle_trace.csv", "text/csv")
    c2.download_button("⬇️ Result summary (CSV)", summary.to_csv(index=False),
                       "result_summary.csv", "text/csv")
    st.dataframe(trace.iloc[::10].round(3), hide_index=True, width="stretch", height=300)
