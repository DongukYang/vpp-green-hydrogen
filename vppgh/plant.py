"""Pooled electrolyzer plant: daily unit commitment with start-up wear and a battery (Section 2.5, Eqs. 11-13).

    max  sum_t [ V_H2 p_t - (C_su + V_H2 E_su) s_t - c_bat d_t ]
    s.t. p_t in {0} U [P_min, P_max]            on/off with a minimum load
         s_t >= u_t - u_{t-1}                   start-up indicator
         p_t + ch_t <= S_t + d_t,  ch_t <= S_t  the plant and its battery are fed by the surplus only
         e_t = e_{t-1} + eta ch_t - d_t / eta   battery state of charge, returned to one half at the end of the day

One mixed-integer program per day (CBC through PuLP); the on/off state is carried from day to day.
"""

import numpy as np
import pulp

from .case import SEC, V_H2

# ---------------------------------------------------------------- plant of the paper (Table 3)
P_MAX = 20.0  # rating [MW]
P_MIN_FRAC = 0.20  # minimum load of the alkaline electrolyzer, share of the rating
SU_FRAC = 0.01  # energy lost in a start hour, share of the rating [MWh per MW]
ESS_P, ESS_E, ETA = 10.0, 20.0, 0.95  # plant battery [MW], [MWh], one-way efficiency
CAPEX_E_USD_KWH, N_CYC = 250.0, 4000.0
C_BAT = CAPEX_E_USD_KWH * 1e3 / N_CYC  # battery cycling cost, 62.5 USD per MWh discharged
STACK_USD_KW, STACK_LIFE_H, H_EQ = 500.0, 80000.0, 10.0  # stack cost, life, equivalent hours per start
CAPEX_EL_KW, CAPEX_P_KW = 1400.0, 150.0  # electrolyzer [USD/kW], battery power [USD/kW]
OM_FIX, C_VAR = 0.02, 9.0  # fixed O&M (share of electrolyzer CAPEX per year), variable cost [USD/MWh]
CRF = 0.07 * 1.07**20 / (1.07**20 - 1)  # capital recovery factor, 7 %, 20 years
A_CURT, DEF_KW_YR = 95.0, 120.0  # avoided-curtailment value [USD/MWh], deferral annuity [USD/kW-yr]
SOLVER = pulp.PULP_CBC_CMD(msg=0)


def degradation_cost(p_max=P_MAX, h_eq=H_EQ):
    """Stack wear per start-stop, Eq. (13) [USD]: stack cost x rating x equivalent hours / stack life."""
    return STACK_USD_KW * 1e3 * p_max * h_eq / STACK_LIFE_H


def lcoh(absorbed_mwh, p_max=P_MAX, ess_p=ESS_P, ess_e=ESS_E):
    """Levelized cost of hydrogen [USD/kg]: capital annuity, fixed and variable O&M over the hydrogen output."""
    capex_el = CAPEX_EL_KW * 1e3 * p_max
    capex_ess = (CAPEX_E_USD_KWH * ess_e + CAPEX_P_KW * ess_p) * 1e3
    kg = absorbed_mwh * 1e3 / SEC
    return (CRF * (capex_el + capex_ess) + OM_FIX * capex_el + C_VAR * absorbed_mwh) / kg


def uc_day(sur, c_su, u_prev, c_bat=C_BAT, p_max=P_MAX, ess_p=ESS_P, ess_e=ESS_E):
    """Commitment of one day. sur: hourly surplus [MW]; c_su: start-up penalty [USD]; u_prev: on/off state before
    the first hour. ess_p = 0 removes the battery. Returns (p, charge, discharge) as arrays, the number of
    starts and the on/off state of the last hour."""
    n = len(sur)
    p_min, su_e = P_MIN_FRAC * p_max, SU_FRAC * p_max
    m = pulp.LpProblem("uc", pulp.LpMaximize)
    p = [pulp.LpVariable(f"p{t}", 0, p_max) for t in range(n)]
    u = [pulp.LpVariable(f"u{t}", cat="Binary") for t in range(n)]
    su = [pulp.LpVariable(f"s{t}", cat="Binary") for t in range(n)]
    ess = ess_p > 0
    if ess:
        ch = [pulp.LpVariable(f"c{t}", 0, ess_p) for t in range(n)]
        ds = [pulp.LpVariable(f"d{t}", 0, ess_p) for t in range(n)]
        soc = [pulp.LpVariable(f"e{t}", 0, ess_e) for t in range(n)]
    m += pulp.lpSum(V_H2 * p[t] - (c_su + V_H2 * su_e) * su[t] - (c_bat * ds[t] if ess else 0) for t in range(n))
    for t in range(n):
        m += p[t] <= p_max * u[t]
        m += p[t] >= p_min * u[t]
        m += su[t] >= u[t] - (u[t - 1] if t else u_prev)
        if ess:
            m += p[t] + ch[t] <= sur[t] + ds[t]  # power balance
            m += ch[t] <= sur[t]
            m += soc[t] == (soc[t - 1] if t else ess_e / 2) + ETA * ch[t] - ds[t] / ETA
        else:
            m += p[t] <= sur[t]
    if ess:
        m += soc[n - 1] >= ess_e / 2
    m.solve(SOLVER)
    val = lambda xs: np.array([v.value() or 0.0 for v in xs])
    zero = np.zeros(n)
    return (
        val(p),
        val(ch) if ess else zero,
        val(ds) if ess else zero,
        int(sum(round(v.value() or 0) for v in su)),
        round(u[-1].value() or 0),
    )


def run_year(sur_all, c_su, c_bat=C_BAT, p_max=P_MAX, ess_p=ESS_P, ess_e=ESS_E):
    """Commitment over all days of sur_all. Returns hourly arrays (p, charge, discharge) and the number of starts.
    Without a battery, a day whose surplus never reaches the minimum load is skipped (the plant stays off)."""
    T = len(sur_all)
    P = np.zeros(T)
    C = np.zeros(T)
    D = np.zeros(T)
    n_su = 0
    u_prev = 0
    for d in range(T // 24):
        sl = slice(24 * d, 24 * d + 24)
        if ess_p == 0 and sur_all[sl].max() < P_MIN_FRAC * p_max:
            u_prev = 0
            continue
        P[sl], C[sl], D[sl], s, u_prev = uc_day(sur_all[sl], c_su, u_prev, c_bat, p_max, ess_p, ess_e)
        n_su += s
    return P, C, D, n_su
