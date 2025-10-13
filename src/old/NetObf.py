import time
import random
import numpy as np
import pandas as pd
import pypowsybl as pp
import matplotlib.pyplot as plt

from copy import deepcopy
from old.SimData import SimulationData


class NetworkObfuscator:
    def __init__(self) -> None:
        self.scen_id = 'T000_M000_N000'
        self.dc = SimulationData()
        self.modifications = pd.DataFrame(
            columns=['scenario_id', 'modif_name', 'elt_name', 'elt_id'], dtype=str)
        self.move_scores: dict[str, pd.DataFrame] = {}
        self.movements = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'elt_id', 'from_bus_id', 'to_bus_id'], dtype=str)
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale']
        )
        self.elts_args = {
            'load': ['p0', 'q0'],
            'line': ['r', 'x', 'b1', 'b2'],
            'generator': ['target_p', 'target_q', 'target_v', 'min_p', 'max_p', 'rated_s']
        }

    def update_scen_id(self, level: str) -> None:
        levels = {s[0]: int(s[1:]) for s in self.scen_id.split('_')}
        levels[level] += 1
        if level == 'T':
            levels['M'] = 0
            levels['N'] = 0
        elif level == 'M':
            levels['N'] = 0
        keys_order = ['T', 'M', 'N']
        self.scen_id = '_'.join(f"{k}{levels[k]:03d}" for k in keys_order)

    def get_modifs(self) -> pd.DataFrame:
        return self.modifications

    def get_scores(self, topo_id: str) -> pd.DataFrame:
        return self.move_scores[topo_id]

    def get_movements(self) -> pd.DataFrame:
        return self.movements

    def modify(self, net: pp.network.Network) -> pp.network.Network:
        self.update_scen_id('T')
        mod_net = deepcopy(net)
        self.create_elts(mod_net)
        self.remove_elts(mod_net)
        self.calc_scores(mod_net)
        return mod_net

    def obfuscate(self, net: pp.network.Network, nb_elts: int) -> pp.network.Network:
        self.update_scen_id('M')
        obf_net = deepcopy(net)
        self.move_elts(obf_net, nb_elts)
        pp.loadflow.run_ac(obf_net)
        return obf_net

    def blur(self, net: pp.network.Network, nb_iter: int) -> None:
        self.update_scen_id('N')
        self.fill_params()
        self.apply_laplace_noise(net, nb_iter)

    def create_elts(self, net) -> None:
        self.modifications.loc[len(self.modifications)] = [
            self.scen_id[:4], 'creation', 'load', 'test_id']

    def remove_elts(self, net) -> None:
        self.modifications.loc[len(self.modifications)] = [
            self.scen_id[:4], 'deletion', 'load', 'test_id']

    def rec_score(self, scores: pd.DataFrame, init_bus: str, tmp_bus: str, lines_list: pd.DataFrame, count: int = 1) -> None:
        buses: pd.Series[str] = pd.concat(
            [lines_list.loc[lines_list['bus1_id'] == tmp_bus, 'bus2_id'],
             lines_list.loc[lines_list['bus2_id'] == tmp_bus, 'bus1_id']])
        for b2 in buses.values:
            old_score = scores.at[init_bus, b2]
            if isinstance(old_score, (int, float)) and ((pd.isna(old_score)) or (old_score > count)):
                scores.at[init_bus, b2] = -count
                self.rec_score(scores, init_bus, b2, lines_list, count+1)

    def calc_scores(self, net: pp.network.Network) -> None:
        busids: list[str] = [bid for bid in net.get_buses()['name'].index]
        scores = pd.DataFrame(columns=busids, index=busids, dtype=int)
        lines_list = net.get_lines()
        for b in scores.columns:
            scores.loc[b, b] = 0.0
            self.rec_score(scores, b, b, lines_list)
        self.move_scores[self.scen_id[:4]] = scores

    def move_elts(self, net: pp.network.Network, nb_elts: int) -> None:
        for elt_name in self.elts_args:
            elt_list = getattr(net, f'get_{elt_name}s')()
            sampled_elts_ids = elt_list.sample(n=nb_elts).index
            for elt_id in sampled_elts_ids:
                print(f'Moving elt: {elt_name}, id {elt_id}')
                self.movements.loc[len(self.movements)] = [
                    self.scen_id[:9], elt_name, elt_id, None, None]
                if elt_name == 'line':
                    self.move_line(net, elt_id)
                else:
                    self.move_single_elt(net, elt_name, elt_id)

    def move_single_elt(self, net: pp.network.Network, elt_name: str, elt_id: str, alpha: float = 16.0, epsilon: float = 1.0) -> None:
        elt_list = getattr(net, f'get_{elt_name}s')()
        bus_id = elt_list.loc[elt_id, 'bus_id']
        voltage_level_id, new_bus_id = self.move_bus(
            net, bus_id, alpha, epsilon)
        params = self.get_elt_params(elt_list, elt_id)
        creator = getattr(net, f'create_{elt_name}s')
        try:
            net.remove_elements(elt_id)
            creator(id=elt_id, bus_id=new_bus_id,
                    voltage_level_id=voltage_level_id, **params)
        except ValueError as e:
            print(f'Creation error: {e}')

    def move_line(self, net: pp.network.Network, elt_id: str, alpha: float = 16.0, epsilon: float = 1.0) -> None:
        elt_list = net.get_lines()
        line_endpoints_ids = {'id': elt_id, 'voltage_level1_id': '',
                              'bus1_id': '', 'voltage_level2_id': '', 'bus2_id': ''}
        for i in range(2):
            bus_id = str(elt_list.loc[elt_id, f'bus{i+1}_id'])
            line_endpoints_ids[f'voltage_level{i+1}_id'], line_endpoints_ids[f'bus{i+1}_id'] = self.move_bus(
                net, bus_id, alpha, epsilon)
        params = self.get_elt_params(elt_list, elt_id)
        net.remove_elements(elt_id)
        net.create_lines(**line_endpoints_ids, **params)

    def get_elt_params(self, elt_list: pd.DataFrame, elt_id: str) -> dict:
        possible_keys = ['name', 'type', 'p0', 'q0',  'b1', 'b2', 'g1', 'g2', 'r', 'x',
                         'energy_source', 'max_p', 'min_p', 'target_p', 'target_q', 'rated_s',
                         'target_v', 'voltage_regulator_on', 'g', 'b', 'model_type',
                         'max_section_count', 'section_count', 'target_deadband']
        elt_params = {}
        elt = elt_list.loc[elt_id]
        for k in possible_keys:
            try:
                elt_params[k] = elt[k]
            except KeyError:
                pass
        return elt_params

    def move_bus(self, net: pp.network.Network, bus_id: str, alpha: float, epsilon: float) -> tuple[str, str]:
        expmech_table = pd.Series(
            np.exp(epsilon*self.move_scores[self.scen_id[:4]][bus_id]/(2*alpha)))
        selected_bus = expmech_table.sample(
            n=1, weights=expmech_table.values).index[0]
        bus_list = net.get_buses()
        voltage_level_id = str(
            bus_list.loc[selected_bus, 'voltage_level_id'])
        buses_at_voltage = net.get_bus_breaker_topology(
            voltage_level_id).buses
        self.movements.loc[len(
            self.movements)-1, ['from_bus_id', 'to_bus_id']] = [bus_id, selected_bus]
        return voltage_level_id, buses_at_voltage.index[buses_at_voltage['bus_id'] == selected_bus][0]

    def fill_params(self, nb_modif: int = 4) -> None:
        pairs = [(elt_name, arg)
                 for elt_name, args in self.elts_args.items() for arg in args]
        selected_pairs = random.sample(pairs, nb_modif)
        for p in selected_pairs:
            self.noise_params.loc[len(self.noise_params)] = [
                self.scen_id, p[0], p[1], 0.0, 5.0*random.random()
            ]

    def apply_laplace_noise(self, net: pp.network.Network, nb_iter: int) -> None:
        self.dc.init_distance_frames(net)
        for i in range(nb_iter):
            variant = self.scen_id + f'_I{i+1:03d}'
            net.clone_variant('InitialState', variant)
            net.set_working_variant(variant)
            scenario_params = self.noise_params.loc[
                self.noise_params['scenario_id'] == self.scen_id]
            for _, row in scenario_params.iterrows():
                elt_list = getattr(net, f'get_{row['elt_name']}s')()

                noisy_values = pd.DataFrame(elt_list[row['arg_name']].apply(
                    lambda x: x + np.random.laplace(row['loc'], abs(x)*row['scale']/100)))
                getattr(net, f'update_{row['elt_name']}s')(noisy_values)
            lf_result = pp.loadflow.run_ac(net)[0]
            self.dc.save_iter_distances(net, variant)
            net.set_working_variant('InitialState')
            net.remove_variant(variant)
        self.dc.save_scen_distances(self.scen_id)


network = pp.network.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                          {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})

test = NetworkObfuscator()
mod_net = test.modify(network)
for i in range(3):
    obf_net = test.obfuscate(mod_net, 2)
    for j in range(3):
        test.blur(obf_net, 10)
# print(test.modifications)
# print(test.movements)
# load id: 0448d86a-c766-11e1-8775-005056c00008
    # line id: 044cd006-c766-11e1-8775-005056c00008
    # generator id: 044ca8f0-c766-11e1-8775-005056c00008
print(test.noise_params)
test.dc.plot_scen_distances()
# network.save('data/network.xml', format='CGMES')
