# SI multi-fuel engine cycle simulator (Objective 1)

Easiest way to use it (no programming)
- Windows: double-click `start_simulator.bat`. Mac/Linux: run `./start_simulator.sh`.
- Needs Python 3.9+ installed. The first start installs the packages (internet needed); a browser tab then opens.
- Or by hand: `pip install -r requirements.txt` then `streamlit run app.py`.
- Change the sliders on the left; the results and charts update at once. Press "Reset everything to defaults" to start over.

Files
- `app.py`             Streamlit web interface (sliders, charts, tables, CSV download)
- `config_td201.json`  every parameter: value, unit, status tag, source, optional bounds
- `si_engine_sim.py`   S0 to S9 (one function per step), plausibility report; `python si_engine_sim.py` runs the gasoline sanity case
- `calibration.py`     S10 (pre-check, E0 calibration, E2-E12 prediction, IVC sensitivity, errors, accept, freeze)
- `test_verification.py` section 5 checks plus guards; run `python -m pytest -v` (needs numpy, scipy, pandas, pytest)

Usage
    import si_engine_sim as s
    r = s.simulate("config_td201.json", "blend", {"ethanol_vol_frac": 0.10, "N_rpm": 2000.0})
    r.metrics, r.validated, r.untrusted_used, r.log
Overrides are SI values (angles in radians), optionally `(value, "STATUS")`.

Points that need an engineer's decision (found while implementing)
1. S4/S7 mass-temperature mismatch: m_air is computed from the whole V_IVC, then m_total = m_air + m_fuel is used
   with T = P V / (m_total R_gas). T_mean at IVC is therefore 309 K, not 330 K (-6.4 %). This feeds wall heat,
   T_b and the EGT proxy. Logged on every run.
2. Energy closure: the pressure equation neglects the change of gamma (1.35 to 1.27); drift is about -19 % of Qc.
   The spec makes this log-only; confirm under decision gate 8.
3. T_b = (m T_mean - m_u T_u)/m_b is ill-conditioned just after ignition; clamped points are logged per run.
4. With the placeholder inputs the gasoline sanity run misses several section 6 ranges (fired peak 47.6 bar, BTE 0.35,
   BSFC 233 g/kWh, EGT 1714 C, peak angle 22.5 deg ATDC). Wall heat is only 7 % of Qc. This is what S10 is for.
5. S10 identifiability: 8 free parameters against power, BSFC and EGT only. The fit can be excellent while the
   individual parameters are not unique; keep the stated bounds and consider fixing some.
6. Knock coefficients (Douglas-type fit) are written from memory and tagged OPEN: verify before enabling.
7. Not implemented because the spec gives no values: IVO/EVC reporting, S10 step 10 (CNG and pressure-trace benchmarks).
8. Bounds for Wiebe a/m, flame development, T_wall, eta_mech and f_exh are proposals, tagged in the source field.
