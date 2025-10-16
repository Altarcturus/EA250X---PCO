import os
import time
import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimData import SimData
from ValueObfuscator import ValueObfuscator
from old.cigre_lv import create_cigre_lv
from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import fill_false


class TopologyObfuscator():
    def __init__(self, sim_data: SimData) -> None:
        self.net = sim_data.get_net()
        self.scen_id = 'T000'
        self.value_obf = ValueObfuscator(sim_data)
        self.created_elts = []
        self.sim_data = sim_data

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'
        self.value_obf.set_base_variant(self.scen_id)

    def save_obf_params(self) -> None:
        self.value_obf.save_noise_params()
        #save_record(self.sim_data, 'fake_elt_selection')

    def obfuscate(self, analyser: ScenarioAnalyser, n_topo: int, n_noise: int, n_iter: int) -> None:
        self.create_elts()
        for _ in range(n_topo):
            self.update_scen_id()
            self.net.clone_variant('InitialState', self.scen_id)
            self.net.set_working_variant(self.scen_id)

            #self.connect_fakes()
            self.sim_data.update_data('topo_choices', self.connect_fakes)
            self.value_obf.obfuscate(analyser, n_noise, n_iter)

            self.net.set_working_variant('InitialState')
            self.net.remove_variant(self.scen_id)
        self.sim_data.update_data('topo_choices', fill_false)
        # selected_fakes.fillna(value=False, inplace=True)

# TODO - Use an input file to create the fake elements, csv or json
    def create_elts(self) -> None:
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

    def disconnect_elts(self):
        # Disconnecting a random number of elts in the network ?
        pass

# TODO - Improve fake elements connection, grouping elts together to create compartments for instance
    def connect_fakes(self, topo_choices) -> pd.DataFrame:
        for elt_id in random.sample(self.created_elts, int(0.5*len(self.created_elts))):
            self.net.connect(elt_id)
            topo_choices.loc[self.scen_id, elt_id] = True
        return topo_choices


if __name__ == '__main__':
    # start = time.time()
    # network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    # grid_loading = time.time()
    # sim_data = SimData(network)
    # analyser = ScenarioAnalyser(network, 0.3, 0.1)
    # top_obf = TopologyObfuscator(sim_data)
    # analyser.calculate_capacity()
    # top_obf.obfuscate(analyser, 5, 5, 10)
    # analyser.save_results()
    # end = time.time()
    # print(
    #     f'Runtimes: loading {grid_loading-start}, obfuscating {end-grid_loading}')
    pass