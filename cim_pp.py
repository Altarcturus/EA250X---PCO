import os
import numpy as np
import pandas as pd
import pandapower as pp

import pandapower.plotting as plt
import pandapower.plotting.colormaps as cmaps
import matplotlib.pyplot as pyplt

from utils import read_cim, apply_params


folder = os.path.join(os.getcwd(), 'example_cim')
net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                        'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])
print(net.load)
pp.runpp(net)
res1 = net.res_bus

# print(net.buseib)
# print(net.bus.where(net.bus.name == 'HickryCk').dropna(how='all'))

# pp.runpp(net)
# print(net.res_bus.iloc[0:5])  # print first few bus results

# bus_geo = net.bus.geo.iloc[0]
# net.bus.geo.fillna(bus_geo, inplace=True)

# cmap_list = [(0.9, "blue"), (1.0, "green"), (1.1, "red")]
# cmap, norm = cmaps.cmap_continuous(cmap_list)

# sizes = plt.get_collection_sizes(net)

# bc = plt.create_bus_collection(
#     net, net.bus.index.values, cmap=cmap, size=sizes['bus'])
# lc = plt.create_line_collection(
#     net, net.line.index.values, use_bus_geodata=True)
# tc = plt.create_trafo_collection(
#     net, net.trafo.index.values, size=sizes["trafo"])
# plt.draw_collections([bc, lc, tc])

params = pd.DataFrame(
    data=[], columns=['eq_type', 'eq_name', 'qtt_type', 'qtt_value'])
params.loc[len(params)] = ['load', 'Hillsbro NegG LD', 'p_mw', 100]
# params.loc[len(params)] = [EqType.load, 'WMVernon LD', 'p_mw', 200]
# params.loc[len(params)] = [EqType.load, 'Summerfl LD', 'q_mvar', 50]
# params.loc[len(params)] = [EqType.load, 'Sunnysde LD', 'p_mw', 200]

apply_params(params, net)
print(net.load)
pp.runpp(net)
res2 = net.res_bus

# sizes = plt.get_collection_sizes(net)

# bc = plt.create_bus_collection(
#     net, net.bus.index.values, cmap=cmap, size=sizes['bus'])
# lc = plt.create_line_collection(
#     net, net.line.index.values, use_bus_geodata=True)
# tc = plt.create_trafo_collection(
#     net, net.trafo.index.values, size=sizes["trafo"])
# plt.draw_collections([bc, lc, tc])
# pyplt.show()

diff = res2-res1
print(np.mean(diff['p_mw']))
