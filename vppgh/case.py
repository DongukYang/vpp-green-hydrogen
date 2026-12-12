"""The four-site case of the paper: sites, VPP portfolios and market parameters (Tables 3 and 4)."""

# ---------------------------------------------------------------- sites (Section 2.1)
# The four wind plants are labelled after their IEEE 30-bus connection buses.
SITES = ("WF-21", "WF-9", "WF-14a", "WF-14b")
EXPORT_LIMIT = {"WF-21": 6.0, "WF-9": 8.0, "WF-14a": 5.0, "WF-14b": 4.0}  # firm export limits E_i [MW]

# ---------------------------------------------------------------- VPP portfolios (Table 4)
# sites, electrolyzer rating [MW], battery power [MW] and energy [MWh], IEEE 30-bus connection bus
VPPS = {
    "VPP1": dict(sites=["WF-21"], el_mw=8.0, ess_p=4.0, ess_e=8.0, bus=21),
    "VPP2": dict(sites=["WF-9"], el_mw=12.0, ess_p=6.0, ess_e=12.0, bus=9),
    "VPP3": dict(sites=["WF-14a", "WF-14b"], el_mw=6.0, ess_p=4.0, ess_e=8.0, bus=14),
}
NAMES = list(VPPS)
VPP_BUS = {v: VPPS[v]["bus"] for v in VPPS}
VPP_SITES = {v: VPPS[v]["sites"] for v in VPPS}

# ---------------------------------------------------------------- market parameters (Table 3)
A_CURT = 95.0  # intercept a of the flexibility price [USD/MWh] (avoided-curtailment value)
B_SLOPE = 8.0  # slope b [USD/MWh per MW]
LHV = 33.33  # lower heating value of hydrogen [kWh/kg]
ETA_EL = 0.66  # electrolyzer efficiency (LHV)
SEC = LHV / ETA_EL  # specific energy consumption, 50.5 kWh/kg
P_H2 = 6.0  # hydrogen price [USD/kg]
C_OM = 6.0  # electrolyzer variable O&M [USD/MWh]
C_W = 3.0  # water and consumables [USD/MWh]
C_CAP = 44.0  # levelized electrolyzer capital charge [USD/MWh]
C_CST = 30.0  # compression, storage and transport [USD/MWh] (1.5 USD/kg)
V_H2 = P_H2 / SEC * 1000  # hydrogen revenue per MWh absorbed, 118.8 USD/MWh
MC = (C_OM + C_W + C_CAP + C_CST) - V_H2  # net marginal cost c_k, -35.8 USD/MWh
ETA_ESS = 0.95  # one-way battery efficiency


def vpp_surplus(profiles):
    """Hourly surplus of each VPP [MW] from the site surplus series S_<site> of profiles.npz."""
    return {v: sum(profiles[f"S_{s}"] for s in VPPS[v]["sites"]) for v in VPPS}
