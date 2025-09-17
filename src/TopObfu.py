import os
import pandas as pd

from utils import read_cim, read_param_file

folder = os.path.join(os.getcwd(), 'data/example_cim')
init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                             'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])


params = read_param_file(
    "data/tweak_params/scenarios/ParamSet_01.json", 1, "tpl_params")

class TopologyTweaker:
    def __init__(self) -> None:
        pass


def delete_line(net, frombus, tobus):
    net.line = net.line[(net.line["from_bus"] != frombus)
                        & (net.line["to_bus"] != tobus)]


delete_line(init_net, 19, 77)

print(params)
