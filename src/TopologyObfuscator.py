import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw

from ValueObfuscator import ValueObfuscator
from cigre_lv import create_cigre_lv
from ScenarioAnalyser import ScenarioAnalyser

class TopologyObfuscator:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.scen_id = 'T000'
        self.creations = {
            'line': pd.DataFrame(columns=['voltage_level1_id', 'connectable_bus1_id',
                                    'voltage_level2_id', 'connectable_bus2_id', 'name', 'r', 'x', 'b1', 'g1', 'b2', 'g2']),
            'load': pd.DataFrame(columns=['voltage_level_id', 'connectable_bus_id', 'name', 'p0', 'q0'])
        }

    def obfuscate(self, n_scen, n_noise, analyser):
        self.create_elts()
        for _ in range(n_scen):
            self.update_scen_id()
            self.net.clone_variant('InitialState', self.scen_id)
            self.net.set_working_variant(self.scen_id)
            self.connect_fakes()
            val_obf = ValueObfuscator(self.net)
            for _ in range(n_noise):
                val_obf.obfuscate(10, analyser)
            print(val_obf.noise_params)

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def create_elts(self):
        # Creation is manual here for the moment
        self.creations['line'].loc['FL615'] = ['VL6', 'R6', 'VL15', 'R15', 'Fake Line 1', 0.11097, 0.0114345, 0, 0, 0, 0]
        self.creations['load'].loc['FLD7'] = ['VL7', 'R7', 'Fake Load 1', 0.03, 0.01]
        for elt_name, data in self.creations.items():
            creator = getattr(self.net, f'create_{elt_name}s')
            creator(data)

    def connect_fakes(self):
        for cdf in self.creations.values():
            selected = cdf.sample(frac=len(cdf)).index
            for elt in selected:
                self.net.connect(elt)

if __name__ == '__main__':
    network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    top_obf = TopologyObfuscator(network)
    analyser = ScenarioAnalyser(network)
    analyser.calculate_capacity(network, 'InitialState')
    top_obf.obfuscate(1, 10, analyser)
    print(analyser.results)
    analyser.aggregate_results()
    print(analyser.agg_results.loc[analyser.agg_results['bus_id'] == 'C17'])