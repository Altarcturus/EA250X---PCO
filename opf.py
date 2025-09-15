import pandapower as pp
import pandapower.networks as pn

# net = pp.create_empty_network()

# min_vm_pu = 0.95
# max_vm_pu = 1.05

# bus1 = pp.create_bus(net, vn_kv=110., min_vm_pu=min_vm_pu, max_vm_pu=max_vm_pu)
# bus2 = pp.create_bus(net, vn_kv=110., min_vm_pu=min_vm_pu, max_vm_pu=max_vm_pu)
# bus3 = pp.create_bus(net, vn_kv=110., min_vm_pu=min_vm_pu, max_vm_pu=max_vm_pu)

# l1 = pp.create_line(net, bus1, bus2, length_km=1.,
#                     std_type='149-AL1/24-ST1A 110.0')
# l2 = pp.create_line(net, bus2, bus3, length_km=1.,
#                     std_type='149-AL1/24-ST1A 110.0')
# l3 = pp.create_line(net, bus1, bus3, length_km=1.,
#                     std_type='149-AL1/24-ST1A 110.0')

# pp.create_load(net, bus3, p_mw=300)

# g1 = pp.create_gen(net, bus1, p_mw=200, min_p_mw=0,
#                    max_p_mw=300, controllable=True, slack=True)
# g2 = pp.create_gen(net, bus2, p_mw=0, min_p_mw=0,
#                    max_p_mw=300, controllable=True)

# pp.create_poly_cost(net, element=g1, et='gen', cp1_eur_per_mw=30)
# pp.create_poly_cost(net, element=g2, et='gen', cp1_eur_per_mw=30)
# print(net.gen)

# pp.runopp(net=net)
# print(net.res_gen)


# net2 = pn.create_cigre_network_hv()
# # net2.gen.loc[0, 'slack'] = True
# net2.gen['min_p_mw'] = [0, 0, 0]
# net2.gen['max_p_mw'] = [1000, 1000, 1000]
# # net2.gen = net2.gen.drop()

# print(net2.gen.iloc[0])

# pp.create_poly_cost(
#     net2, element=net2.gen.iloc[0][1:], et='gen', cp1_eur_per_mw=30)
# pp.create_poly_cost(
#     net2, element=net2.gen.iloc[1][1:], et='gen', cp1_eur_per_mw=30)
# pp.create_poly_cost(
#     net2, element=net2.gen.iloc[2][1:], et='gen', cp1_eur_per_mw=30)

# pp.runopp(net2)
# print(net2.res_gen)

# net3 = pn.create_cigre_network_lv()
# net3.ext_grid.loc[0, 'in_service'] = False

# g1 = pp.create_gen(net3, 0, p_mw=5, min_p_mw=0,
#                    max_p_mw=10, controllable=True, slack=True)
# # g2 = pp.create_gen(net3, 0, p_mw=0, min_p_mw=0,
# #                    max_p_mw=300, controllable=True)

# pp.create_poly_cost(net3, element=g1, et='gen', cp1_eur_per_mw=30)
# # pp.create_poly_cost(net3, element=g2, et='gen', cp1_eur_per_mw=30)
# print(net3.bus)
# print(net3.gen)
# print(net3.load)
# # print(net3.bus)
# pp.runopp(net=net3)
# print(net3.res_gen)

net4 = pn.example_multivoltage()
print(net4.gen)

net5 = pp.create_empty_network()

bus1 = pp.create_bus(net5, vn_kv=220., )
bus2 = pp.create_bus(net5, vn_kv=220.)
bus3 = pp.create_bus(net5, vn_kv=220.)
bus4 = pp.create_bus(net5, vn_kv=220.)

pp.create_load(net5, bus1, p_mw=10, q_mvar=2)
pp.create_load(net5, bus2, p_mw=90, q_mvar=10)
pp.create_load(net5, bus3, p_mw=80, q_mvar=10)
pp.create_load(net5, bus4, p_mw=50, q_mvar=10)

l1 = pp.create_line(net5, from_bus=bus1, to_bus=bus2,
                    length_km=10., std_type='490-AL1/64-ST1A 220.0')
l2 = pp.create_line(net5, from_bus=bus1, to_bus=bus3,
                    length_km=10., std_type='490-AL1/64-ST1A 220.0')
l3 = pp.create_line(net5, from_bus=bus2, to_bus=bus2,
                    length_km=10., std_type='490-AL1/64-ST1A 220.0')
l4 = pp.create_line(net5, from_bus=bus3, to_bus=bus4,
                    length_km=1., std_type='490-AL1/64-ST1A 220.0')

g1 = pp.create_gen(net5, bus1, p_mw=100, slack=True)

pp.runpp(net5)
print(net5.res_bus)
print(net5.res_gen)
print(net5.res_line)
