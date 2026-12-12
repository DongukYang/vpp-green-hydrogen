"""IEEE 30-bus study network (pandapower case30): feasible base cases and the hourly OPF model of Section 3.5.

The base case of the dataset loads line 5-7 (pandapower line 9, MATPOWER branch 6-8, rated 32 MVA) to
111.8 %. The deliverability tests start from a base case in which every branch is within its rating:

    rating       line 5-7 re-rated (40 MVA by default, base loading 89 %); dispatch and set-points kept
    redispatch   32 MVA kept; the dispatch closest to the dataset's (least squared deviation of the
                 generator outputs) that brings every line within its rating
    opf          32 MVA kept; the cost-minimising dispatch of the dataset
"""

import numpy as np
import pandapower as pp
import pandapower.networks as pn

from .case import VPP_BUS

P_EL = 20.0  # pooled electrolyzer plant [MW]
LINE57 = 9  # pandapower line index of bus 5 - bus 7


def feasible_base(mode, rating57, load_scale=1.0):
    """Return (net with a feasible base case, dispatch p_gen, slack import p0, gen vm set-points, slack vm)."""
    net = pn.case30()
    if load_scale != 1.0:
        net.load["p_mw"] *= load_scale
        net.load["q_mvar"] *= load_scale
        net.gen["p_mw"] *= load_scale
    pp.runpp(net, enforce_q_lims=True, numba=False)
    if mode == "rating":
        net.line.at[LINE57, "max_i_ka"] = rating57 / (np.sqrt(3) * net.bus.vn_kv.at[int(net.line.from_bus[LINE57])])
        pp.runpp(net, enforce_q_lims=True, numba=False)
        return net, net.gen.p_mw.values.copy(), float(net.res_ext_grid.p_mw.iloc[0]), net.gen.vm_pu.values.copy(), 1.0
    p_case = net.gen.p_mw.values.copy()
    slack0 = float(net.res_ext_grid.p_mw.iloc[0])
    if mode == "redispatch":
        net.poly_cost.drop(net.poly_cost.index, inplace=True)
        for i, g in enumerate(net.gen.index):
            pp.create_poly_cost(net, g, "gen", cp1_eur_per_mw=-2 * p_case[i], cp2_eur_per_mw2=1.0)
        pp.create_poly_cost(net, net.ext_grid.index[0], "ext_grid", cp1_eur_per_mw=-2 * slack0, cp2_eur_per_mw2=1.0)
    net.gen["controllable"] = True
    net.gen["min_p_mw"] = 0.0
    net.ext_grid["min_p_mw"] = 0.0
    net.ext_grid["max_p_mw"] = 80.0
    net.line["max_loading_percent"] = 100.0
    net.bus["min_vm_pu"] = 0.95
    net.bus["max_vm_pu"] = 1.05
    pp.runopp(net, numba=False)
    p_new = net.res_gen.p_mw.values.copy()
    vm_new = net.res_gen.vm_pu.values.copy()
    p0 = float(net.res_ext_grid.p_mw.iloc[0])
    vs = float(net.res_bus.vm_pu.at[int(net.ext_grid.bus.iloc[0])])
    base = pn.case30()
    base.gen["p_mw"] = p_new
    base.gen["vm_pu"] = vm_new
    base.ext_grid["vm_pu"] = vs
    pp.runpp(base, enforce_q_lims=False, numba=False)
    return base, p_new, p0, vm_new, vs


def fix_dispatch(net, p_gen, vm_gen, vs, p0, free_voltage=False):
    """Hold the generators at the base-case dispatch and set-points; the slack may import up to its base-case value."""
    net.gen["p_mw"] = p_gen
    net.gen["vm_pu"] = vm_gen
    net.ext_grid["vm_pu"] = vs
    net.poly_cost.drop(net.poly_cost.index, inplace=True)
    net.gen["min_p_mw"] = net.gen.p_mw
    net.gen["max_p_mw"] = net.gen.p_mw
    net.gen["controllable"] = True
    for g in net.gen.index:
        pp.create_poly_cost(net, g, "gen", cp1_eur_per_mw=0.0)
    net.ext_grid["min_p_mw"] = 0.0
    net.ext_grid["max_p_mw"] = p0 * 1.001 + 0.01
    net.ext_grid["min_q_mvar"] = -300.0
    net.ext_grid["max_q_mvar"] = 300.0
    pp.create_poly_cost(net, net.ext_grid.index[0], "ext_grid", cp1_eur_per_mw=0.01)
    net.line["max_loading_percent"] = 100.0 + 1e-3
    net.bus["min_vm_pu"] = 0.95
    net.bus["max_vm_pu"] = 1.05
    if not free_voltage:  # set-points held
        for b, v in zip(list(net.gen.bus) + list(net.ext_grid.bus), list(vm_gen) + [vs]):
            net.bus.loc[b, ["min_vm_pu", "max_vm_pu"]] = [v - 1e-4, v + 1e-4]
    net.load["controllable"] = False


def add_surplus(net):
    """One curtailable injection per VPP at its bus (0 <= p <= S_k(t), set hour by hour)."""
    sg = {}
    for k, b in VPP_BUS.items():
        sg[k] = pp.create_sgen(
            net,
            bus=b,
            p_mw=0.0,
            q_mvar=0.0,
            min_p_mw=0.0,
            max_p_mw=0.0,
            min_q_mvar=0.0,
            max_q_mvar=0.0,
            controllable=True,
            name=f"wind_{k}",
        )
        pp.create_poly_cost(net, sg[k], "sgen", cp1_eur_per_mw=0.0)
    return sg


def build(mode, rating57, el_bus, plant_max=P_EL, load_scale=1.0, free_voltage=False):
    """OPF model: surplus of each VPP at its bus, the plant as a controllable load 0..plant_max at el_bus
    (Q between 0 and 0.1 P), no export, voltages within +-5 %, every line within its rating.
    Returns (net, sgen index per VPP, load index of the plant, base-case loadings, dispatch, base import)."""
    base, p_gen, p0, vm_gen, vs = feasible_base(mode, rating57, load_scale)
    L0 = base.res_line.loading_percent.values.copy()
    assert L0.max() <= 100.05, f"base case not feasible: max loading {L0.max():.1f} %"
    net = pn.case30()
    if load_scale != 1.0:
        net.load["p_mw"] *= load_scale
        net.load["q_mvar"] *= load_scale
    if mode == "rating":
        net.line.at[LINE57, "max_i_ka"] = base.line.max_i_ka.at[LINE57]
    fix_dispatch(net, p_gen, vm_gen, vs, p0, free_voltage)
    sg = add_surplus(net)
    el = pp.create_load(
        net,
        bus=el_bus,
        p_mw=0.0,
        q_mvar=0.0,
        min_p_mw=0.0,
        max_p_mw=plant_max,
        min_q_mvar=0.0,
        max_q_mvar=0.1 * plant_max,
        controllable=True,
        name="EL",
    )
    pp.create_poly_cost(net, el, "load", cp1_eur_per_mw=-1.0)
    return net, sg, el, L0, p_gen, p0
