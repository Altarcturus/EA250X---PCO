import time
import numpy as np
import pandas as pd
import pypowsybl as pp

from copy import deepcopy


class TopologyObfuscator:
    def __init__(self, net: pp.network.Network) -> None:
        self.net = net
        self.distance_scores = self.init_scores()

    def init_scores(self) -> pd.DataFrame:
        busids = [bid for bid in self.net.get_buses()['name'].index]
        return pd.DataFrame(columns=busids, index=busids, dtype=int)

    def rec_score(self, init_bus: str, tmp_bus: str, lines_list: pd.DataFrame, count: int = 1) -> None:
        buses: pd.Series[str] = pd.concat(
            [lines_list.loc[lines_list['bus1_id'] == tmp_bus, 'bus2_id'],
             lines_list.loc[lines_list['bus2_id'] == tmp_bus, 'bus1_id']])
        for b2 in buses.values:
            old_score = self.distance_scores.at[init_bus, b2]
            if isinstance(old_score, (int, float)):
                if (pd.isna(old_score)) or (old_score > count):
                    self.distance_scores.at[init_bus, b2] = -count
                    self.rec_score(init_bus, b2, lines_list, count+1)

    def fill_scores(self):
        print(f'Calculating scores...')
        start = time.time()
        lines_list = self.net.get_lines()
        for b in self.distance_scores.columns:
            self.distance_scores.loc[b, b] = 0.5
            self.rec_score(b, b, lines_list)
        end = time.time()
        print(f'Runtime: {end-start} s.')

    def get_elt_params(self, elt_list: pd.DataFrame, elt_id: str) -> dict:
        possible_keys = ['name', 'type', 'p0', 'q0',  'b1', 'b2', 'g1', 'g2', 'r', 'x',
                         'energy_source', 'max_p', 'min_p', 'target_p', 'target_q', 'rated_s',
                         'target_v', 'voltage_regulator_on', 'g', 'b', 'model_type',
                         'max_section_count', 'section_count', 'target_deadband']
        elt_params = {}
        elt = elt_list.loc[elt_id]
        self.modif_net.remove_elements(elt_id)
        for k in possible_keys:
            try:
                elt_params[k] = elt[k]
            except KeyError:
                pass
        return elt_params

    def move_bus(self, bus_id: str, alpha: float, epsilon: float) -> tuple[str, str]:
        expmech_table = pd.Series(
            np.exp(epsilon*self.distance_scores[bus_id]/(2*alpha)))
        selected_bus = expmech_table.sample(n=1, weights=expmech_table.values)
        bus_list = self.modif_net.get_buses()
        voltage_level_id = str(
            bus_list.loc[selected_bus.index[0], 'voltage_level_id'])
        buses_at_voltage = self.modif_net.get_bus_breaker_topology(
            voltage_level_id).buses
        return voltage_level_id, buses_at_voltage.index[buses_at_voltage['bus_id'] == selected_bus.index[0]][0]

    def move_single_elt(self, elt_name: str, elt_id: str, alpha: float = 16.0, epsilon: float = 1.0) -> None:
        elt_list = getattr(self.modif_net, f'get_{elt_name}s')()
        bus_id = elt_list.loc[elt_id, 'bus_id']
        voltage_level_id, new_bus_id = self.move_bus(bus_id, alpha, epsilon)
        params = self.get_elt_params(elt_list, elt_id)
        creator = getattr(self.modif_net, f'create_{elt_name}s')
        try:
            creator(id=elt_id, bus_id=new_bus_id,
                    voltage_level_id=voltage_level_id, **params)
        except ValueError as e:
            print(f'Creation error: {e}')

    def move_line(self, elt_id: str, alpha: float = 16.0, epsilon: float = 1.0) -> None:
        elt_list = self.modif_net.get_lines()
        line_endpoints_ids = {'id': elt_id, 'voltage_level1_id': '',
                              'bus1_id': '', 'voltage_level2_id': '', 'bus2_id': ''}
        for i in range(2):
            bus_id = str(elt_list.loc[elt_id, f'bus{i+1}_id'])
            line_endpoints_ids[f'voltage_level{i+1}_id'], line_endpoints_ids[f'bus{i+1}_id'] = self.move_bus(
                bus_id, alpha, epsilon)
        params = self.get_elt_params(elt_list, elt_id)
        self.modif_net.create_lines(**line_endpoints_ids, **params)

    def obfuscate(self, nb_elts: int = 1) -> pp.network.Network:
        # self.net.clone_variant('InitialState', scenario_id)
        # self.net.set_working_variant(scenario_id)
        self.modif_net = deepcopy(self.net)
        elt_names = ['load', 'generator', 'line']
        for elt_name in elt_names:
            elt_list = getattr(self.modif_net, f'get_{elt_name}s')()
            sampled_elts_ids = elt_list.sample(n=nb_elts).index
            for elt_id in sampled_elts_ids:
                print(f'Moving elt: {elt_name}, id {elt_id}')
                if elt_name == 'line':
                    self.move_line(elt_id)
                else:
                    self.move_single_elt(elt_name, elt_id)
        pp.loadflow.run_ac(self.modif_net)
        return self.modif_net

    # def create_topo_scenarios(self, nb_scen):
    #     for scenario in range(nb_scen):
    #         scenario_id = f'Obf_T{scenario:03d}'
    #         self.obfuscate(scenario_id, 5)


if __name__ == '__main__':
    network = pp.network.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                              {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
    print(network.get_shunt_compensators().keys())
    topobf = TopologyObfuscator(network)
    topobf.fill_scores()
    # load id: 0448d86a-c766-11e1-8775-005056c00008
    # line id: 044cd006-c766-11e1-8775-005056c00008
    # generator id: 044ca8f0-c766-11e1-8775-005056c00008
    # topobf.move_single_elt('generator', '044ca8f0-c766-11e1-8775-005056c00008')
    topobf.obfuscate(5)
    pp.loadflow.run_ac(network)
    print(network.get_generators())

    # network.save('data/network.xml', format='CGMES')
