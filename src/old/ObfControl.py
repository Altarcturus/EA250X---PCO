import pandas as pd
import pypowsybl.network as nw

from NetMod import NetworkModifier
from old.SimData import SimulationData
from old.CapCal import CapacityCalculator
from old.cigre_lv import create_cigre_lv
from TopObf2 import TopologyObfuscator


class ObfuscationController:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.sim_data = SimulationData()
        self.cap_cal = CapacityCalculator(0.5, 0.1)
        self.nw_modifier = TopologyObfuscator(net)

    def simulate(self, n_scen: int, n_move: int, n_noise: int) -> None:
        self.cap_cal.calculate(self.net, 'BaseNet')
        for _ in range(n_scen):
            self.nw_modifier.obfuscate(
                n_move, n_noise, self.sim_data, self.cap_cal)
        print(self.nw_modifier.move_scores['T001'])
        # self.sim_data.save_record(self.nw_modifier.get_modifications())
        print(self.sim_data.scenario_distances)
        print(self.sim_data.modifications)
        print(self.sim_data.movements)
        print(self.sim_data.noise_params)
        self.cap_cal.results.to_csv('data/capacities.csv')

    # def get_modifications(self):
    #     return self.nw_modifier.modifications


# network = nw.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
#                   {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
obf_ctrl = ObfuscationController(network)
obf_ctrl.simulate(1, 3, 3)
