import time
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from copy import deepcopy
from ValObf import ValueObfuscator
from old.SimData import SimulationData


class TopologyObfuscator:
    def __init__(self, net: nw.Network, scen_id: str, scores: pd.DataFrame) -> None:
        self.net = net
        self.move_scores = scores
        self.scen_id = f'{scen_id}_M000'
        self.elts_to_move = ['load']
        self.movements = pd.DataFrame(
            columns=['scenario_id', 'elt_name',
                     'elt_id', 'from_bus_id', 'to_bus_id'],
            index=pd.RangeIndex(0, name='movements'),
            dtype=str)

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[6:])+1
        self.scen_id = f'{self.scen_id[:6]}{next_id:03d}'

    def get_movements(self) -> pd.DataFrame:
        return self.movements

    def obfuscate(self, nb_elts: int, n_noise: int, sim_data: SimulationData, cap_calc) -> None:
        self.update_scen_id()
        obf_net = deepcopy(self.net)
        self.move_elts(obf_net, nb_elts)
        lf.run_ac(obf_net)
        val_obf = ValueObfuscator(obf_net, self.scen_id, sim_data)
        for _ in range(n_noise):
            val_obf.blur(10, cap_calc)
        # sim_data.save_noise_params(val_obf.get_noise_params())
        sim_data.save_record(val_obf.get_noise_params())

    def move_elts(self, net: nw.Network, nb_elts: int) -> None:
        for elt_name in self.elts_to_move:
            elt_list = getattr(net, f'get_{elt_name}s')()
            sampled_elts_ids = elt_list.sample(n=nb_elts).index
            for elt_id in sampled_elts_ids:
                # print(f'Moving elt: {elt_name}, id {elt_id}')
                self.movements.loc[len(self.movements)] = [
                    self.scen_id[:9], elt_name, elt_id, None, None]
                if elt_name == 'line':
                    self.move_line(net, elt_id)
                else:
                    self.move_single_elt(net, elt_name, elt_id)

    def move_single_elt(self, net: nw.Network, elt_name: str, elt_id: str, alpha: float = 10.0, epsilon: float = 1.0) -> None:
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

    def move_line(self, net: nw.Network, elt_id: str, alpha: float = 10.0, epsilon: float = 1.0) -> None:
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

    def move_bus(self, net: nw.Network, bus_id: str, alpha: float, epsilon: float) -> tuple[str, str]:
        expmech_table = pd.Series(
            np.exp(epsilon*self.move_scores[bus_id]/(2*alpha)))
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
