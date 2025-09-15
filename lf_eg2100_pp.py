import numpy as np
import pandapower as pp


net = pp.create_empty_network()

bus1 = pp.create_bus(net, vn_kv=220)
bus2 = pp.create_bus(net, vn_kv=220)
bus3 = pp.create_bus(net, vn_kv=220)
bus4 = pp.create_bus(net, vn_kv=220)
bus5 = pp.create_bus(net, vn_kv=220)
bus6 = pp.create_bus(net, vn_kv=220)
bus7 = pp.create_bus(net, vn_kv=220)
bus8 = pp.create_bus(net, vn_kv=220)

A = 51
r = 0.05
x = 0.5
c = (3e-6/(2*np.pi*50))*1e9
i = 5

l12 = pp.create_line_from_parameters(
    net, from_bus=bus1, to_bus=bus2, length_km=62.5, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l23 = pp.create_line_from_parameters(
    net, from_bus=bus2, to_bus=bus3, length_km=100, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l26 = pp.create_line_from_parameters(
    net, from_bus=bus2, to_bus=bus6, length_km=200, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l28 = pp.create_line_from_parameters(
    net, from_bus=bus2, to_bus=bus8, length_km=112.5, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l34 = pp.create_line_from_parameters(
    net, from_bus=bus3, to_bus=bus4, length_km=100, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l45 = pp.create_line_from_parameters(
    net, from_bus=bus4, to_bus=bus5, length_km=150, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l56 = pp.create_line_from_parameters(
    net, from_bus=bus5, to_bus=bus6, length_km=150, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l67 = pp.create_line_from_parameters(
    net, from_bus=bus6, to_bus=bus7, length_km=90, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)
l78 = pp.create_line_from_parameters(
    net, from_bus=bus7, to_bus=bus8, length_km=90, r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)

load4 = pp.create_load(net, bus=bus4, p_mw=162.5+0.1*A, q_mvar=30)
load6 = pp.create_load(net, bus=bus6, p_mw=230-0.5*A, q_mvar=10)
load8 = pp.create_load(net, bus=bus8, p_mw=210, q_mvar=30)

shunt3 = pp.create_shunt(net, bus=bus3, p_mw=0, q_mvar=100)
# sgen3 = pp.create_sgen(net, bus=bus3, p_mw=0, q_mvar=100)
# shunt5 = pp.create_shunt(net, bus=bus5, p_mw=0, q_mvar=0.2+0.1*A)
load5 = pp.create_load(net, bus=bus5, p_mw=0, q_mvar=0.2+0.1*A)

ext_grid1 = pp.create_ext_grid(net, bus=bus1)
gen7 = pp.create_gen(net, bus=bus7, p_mw=212.5)

pp.runpp(net, run_control=True)
print(net.res_bus)
