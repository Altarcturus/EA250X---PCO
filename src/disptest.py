import os
from utils import read_cim

import pandapower as pp
import pandapower.plotting as plt
import pandapower.plotting.colormaps as cmaps
import matplotlib.pyplot as pyplt


folder = os.path.join(os.getcwd(), 'data/example_cim')
net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                        'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])
pp.runpp(net)

print(net.bus.diagram)
# simple plot of net with existing geocoordinates or generated artificial geocoordinates
bus_geo = net.bus.geo.iloc[0]
net.bus.geo.fillna(bus_geo, inplace=True)

cmap_list = [(0.9, "blue"), (1.0, "green"), (1.1, "red")]
cmap, norm = cmaps.cmap_continuous(cmap_list)

sizes = plt.get_collection_sizes(net)

bc = plt.create_bus_collection(
    net, net.bus.index.values, cmap=cmap, size=sizes['bus'])
lc = plt.create_line_collection(
    net, net.line.index.values, use_bus_geodata=True)
tc = plt.create_trafo_collection(
    net, net.trafo.index.values, size=sizes["trafo"])
nc = plt.create_annotation_collection(
    texts=net.bus.name.values, coords=net.bus.diagram.values, size=sizes['bus'])
plt.draw_collections([bc, lc, tc, nc])
pyplt.show()
