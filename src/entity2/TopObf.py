import random
import pandas as pd
import numpy as np

import pypowsybl.network as nw

from cigre_lv import create_cigre_lv
from ValObf import ValueObfuscator
from SimData import SimulationData


class TopologyObfuscator:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.scen_id = 'T000'
        # Modifications has to be optimised
        self.modifications = pd.DataFrame(
            columns=['scenario_id', 'modif_name',
                     'elt_name', 'elt_id', 'bus1_id', 'bus2_id'],
            index=pd.RangeIndex(0, name='modifications'),
            dtype=str)
        self.creations = {
            'line': pd.DataFrame(columns=['voltage_level1_id', 'connectable_bus1_id',
                                    'voltage_level2_id', 'connectable_bus2_id', 'name', 'r', 'x', 'b1', 'g1', 'b2', 'g2']),
            'load': pd.DataFrame(columns=['voltage_level_id', 'connectable_bus_id', 'name', 'p0', 'q0'])
        }
        self.move_scores = pd.DataFrame()
        self.scen_configs = pd.DataFrame(data={'scen_id': ['T001', 'T002'], 'elt_id': ['FL615', 'FL615'], 'connected': [False, True]})

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[1:])+1
        self.scen_id = f'{self.scen_id[:1]}{next_id:03d}'

    def calc_scores(self) -> None:
        busids: list[str] = [bid for bid in self.net.get_buses()['name'].index]
        self.move_scores = pd.DataFrame(
            columns=busids, index=busids, dtype=float)
        lines_list = self.net.get_lines()
        for b in self.move_scores.columns:
            self.move_scores.loc[b, b] = 1.0
            self.rec_score(b, b, lines_list)

    def rec_score(self, init_bus: str, tmp_bus: str, lines_list: pd.DataFrame, old_z: complex = 0.0) -> None:
        df1 = lines_list.loc[lines_list['bus1_id']
                             == tmp_bus, ['bus2_id', 'r', 'x']]
        df1.rename(columns={'bus2_id': 'next_bus_id'}, inplace=True)
        df2 = lines_list.loc[lines_list['bus2_id']
                             == tmp_bus, ['bus1_id', 'r', 'x']]
        df2.rename(columns={'bus1_id': 'next_bus_id'}, inplace=True)
        next_nodes = pd.concat([df1, df2])
        for _, row in next_nodes.iterrows():
            old_score = self.move_scores.at[init_bus, row['next_bus_id']]
            new_z = old_z + complex(row['r'], row['x'])
            new_score = 1/(10*np.abs(new_z) + 1)
            if isinstance(old_score, float) and ((pd.isna(old_score)) or (old_score < new_score)):
                self.move_scores.at[init_bus, row['next_bus_id']] = new_score
                self.rec_score(init_bus, row['next_bus_id'], lines_list, new_z)

    def obfuscate(self, nb_scen, n_noise, cap_calc):
        #self.move_elts()
        self.create_elts()
        for s in range(nb_scen):
            self.update_scen_id()
            self.net.clone_variant('InitialState', self.scen_id)
            self.net.set_working_variant(self.scen_id)
            self.connect_fake_elts()
            val_obf = ValueObfuscator(self.net, self.scen_id, SimulationData())
            for n in n_noise:
                val_obf.blur(100, cap_calc)
            
    def create_elts(self) -> None:
        # res = {'line': pd.DataFrame(columns=['voltage_level1_id', 'connectable_bus1_id',
        #                             'voltage_level2_id', 'connectable_bus2_id', 'name', 'r', 'x', 'b1', 'g1', 'b2', 'g2'])}
        self.creations['line'].loc['FL615'] = ['VL6', 'R6', 'VL15', 'R15', 'Fake Line 1', 0.11097, 0.0114345, 0, 0, 0, 0]
        self.creations['load'].loc['FLD7'] = ['VL7', 'R7', 'Fake Load 1', 0.03, 0.01]
        for elt_name, data in self.creations.items():
            creator = getattr(self.net, f'get_{elt_name}')
            creator(data)
            self.modifications.loc[len(self.modifications)] = [
                self.scen_id, 'creation', 'line', 'FL615']
        
    def connect_fake_elts(self):
        for elt_name, data in self.creations.items():
            selected = data.sample(frac=len(data)*random.random()).index
            for elt in selected:
                self.net.connect(elt)

    def gen_configs(self):
        nb_scen = 2**(sum(len(data) for data in self.creations.values()))
        for elt_name, data in self.creations.items():
            for _, row in data.iterrows():
                self.scen_configs.loc[len(self.scen_configs)] = []       

    def remove_elts(self, net) -> None:
        self.modifications.loc[len(self.modifications)] = [
            self.scen_id, 'deletion', 'load', 'test_id']

    def move_elts(self):
        pass


network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
# top_obf = TopologyObfuscator(network)
# top_obf.calc_scores()
res = {'line': pd.DataFrame(columns=['voltage_level1_id', 'connectable_bus1_id',
                                    'voltage_level2_id', 'connectable_bus2_id', 'name', 'r', 'x', 'b1', 'g1', 'b2', 'g2'])}
res['line'].loc['Ltest'] = ['VL8', 'R8', 'VL11', 'R11', 'Line Test', 0, 0, 0, 0, 0, 0]
network.create_lines(res['line'])
network.connect('Ltest')
print(network.get_lines())
