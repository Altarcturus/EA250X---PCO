import os
import time
import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from ValueObfuscator import ValueObfuscator
from old.cigre_lv import create_cigre_lv
from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import SimUtils


class TopologyObfuscator():
    def __init__(self, net: nw.Network, analyser: ScenarioAnalyser) -> None:
        self.net = net
        self.scen_id = 'T000'
        self.analyser = analyser
        self.value_obf = ValueObfuscator(net, analyser)
        # self.creations = {
        #     'line': pd.DataFrame(
        #         columns=['voltage_level1_id', 'connectable_bus1_id', 'voltage_level2_id',
        #                  'connectable_bus2_id', 'name', 'r', 'x', 'b1', 'g1', 'b2', 'g2']),
        #     'load': pd.DataFrame(
        #         columns=['voltage_level_id', 'connectable_bus_id', 'name', 'p0', 'q0'])
        # }
        self.created_elts = []
        self.selected_fakes = pd.DataFrame(dtype=bool)

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'
        self.value_obf.set_base_variant(self.scen_id)

    def save_obf_params(self) -> None:
        self.value_obf.save_noise_params()
        SimUtils.save_record(self.selected_fakes, 'fake_elt_selection')

    def obfuscate(self, n_topo: int, n_noise: int) -> None:
        self.create_elts()
        for _ in range(n_topo):
            self.update_scen_id()
            self.net.clone_variant('InitialState', self.scen_id)
            self.net.set_working_variant(self.scen_id)

            self.connect_fakes()
            self.value_obf.obfuscate(n_noise, 10)

            self.net.set_working_variant('InitialState')
            self.net.remove_variant(self.scen_id)

# TODO - Use an input file to create the fake elements, csv or json
    def create_elts(self) -> None:
        # for elt_name, data in self.creations.items():
        #     data = pd.read_csv(f'data/params/{elt_name}_creation.csv', index_col='id')
        #     creator = getattr(self.net, f'create_{elt_name}s')
        #     creator(data)
        created_ids = []
        for fname in os.listdir('data/params'):
            if fname.endswith('creation.csv'):
                elt_name = fname.split('_')[0]
                creator = getattr(self.net, f'create_{elt_name}s')
                data = pd.read_csv(
                    f'data/params/{elt_name}_creation.csv', index_col='id')
                creator(data)
                created_ids += data.index.to_list()
        self.created_elts = created_ids

        # Creation is manual here for the moment
        # self.creations['line'].loc['F_UG1_R06_R15'] = [
        #     'VL06', 'R06', 'VL15', 'R15', 'Fake Line 1', 0.11097, 0.0114345, 0, 0, 0, 0
        # ]
        # self.creations['line'].loc['F_UG1_R14_C12'] = [
        #     'VL14', 'R14', 'VL32', 'C12', 'Fake Line 2', 0.22194, 0.022869, 0, 0, 0, 0
        # ]
        # self.creations['load'].loc['F_LDR07'] = [
        #     'VL07', 'R07', 'Fake Load 1', 0.03, 0.01
        # ]
        # for elt_name, data in self.creations.items():
        #     creator = getattr(self.net, f'create_{elt_name}s')
        #     creator(data)
        #     SimUtils.save_record(data, f'{elt_name}_creation')
        #     self.selected_fakes[data.index] = pd.DataFrame(columns=data.index)

    def disconnect_elts(self):
        # Disconnecting a random number of elts in the network ?
        pass

# TODO - Improve fake elements connection, grouping elts together to create compartments for instance
    def connect_fakes(self) -> None:
        for elt_id in random.sample(self.created_elts, int(0.5*len(self.created_elts))):
            self.net.connect(elt_id)
            self.selected_fakes.loc[self.scen_id, elt_id] = True
        self.selected_fakes.fillna(value=False, inplace=True)


if __name__ == '__main__':
    start = time.time()
    network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    grid_loading = time.time()
    analyser = ScenarioAnalyser(network, 0.3, 0.1)
    top_obf = TopologyObfuscator(network, analyser)
    analyser.calculate_capacity()
    top_obf.obfuscate(5, 5)
    analyser.save_results()
    end = time.time()
    print(
        f'Runtimes: loading {grid_loading-start}, obfuscating {end-grid_loading}')
