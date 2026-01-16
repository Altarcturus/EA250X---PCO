import os
import logging
import numpy as np
import random as rd
import pandas as pd

from typing import Any, Optional
from itertools import combinations
from Network import ObfNetwork
from NetworkAnalyser import NetworkAnalyser

LINE_DATA = pd.DataFrame({
    'c_nf_per_km': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'r_ohm_per_km': [0.162, 0.2647, 0.822, 0.4917, 1.3207, 2.0167],
    'x_ohm_per_km': [0.0832, 0.0823, 0.0847, 0.2847, 0.321, 0.3343],
    'max_i_ka': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    'type': ['cs', 'cs', 'cs', 'ol', 'ol', 'ol']}, index=pd.Index(['UG1', 'UG2', 'UG3', 'OH1', 'OH2', 'OH3'], name='id'))

COLS_TO_KEEP = {
    'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
    'load': ['voltage_level_id', 'bus_id', 'p0', 'q0'],
    'generator': ['voltage_level_id', 'bus_id', 'max_p', 'min_p', 'target_p', 'target_q', 'target_v', 'rated_s', 'voltage_regulator_on']
}

logger = logging.getLogger('Logger')


class FakesGenerator:
    """
        Class handling the creation of fake elements in the network to obfuscate.

        Attributes
        ----------
        net: ObfNetwork
            The net in which to create the elements
        gen_params: pd.DataFrame
            Generation parameters: type, number, sensibility, ...
        analyser: NetworkAnalyser
            Analyser used to determine where to create the fake elements
    """

    _net: ObfNetwork
    _gen_params: pd.DataFrame
    _analyser: NetworkAnalyser

    def __init__(self, net: ObfNetwork, analyser: NetworkAnalyser, gen_params: pd.DataFrame) -> None:
        self._net = net
        self._gen_params = gen_params
        self._analyser = analyser

    def create_fake_elts(self) -> None:
        """
            Create all the fake elements from the generation params.
        """

        for _, row in self._gen_params.iterrows():
            getattr(self, f"_create_fake_{row.elt_name}s")(**row)

    def _create_fake_loads(self, **kwargs):
        """
            Create the fake loads.

            Accepted Kwargs
            ---------------
            sensitivity: float
                The proportion of nodes considered for the creation.
            nb_fakes: int
                The number of fake elements to create.
        """

        res_df = pd.DataFrame(
            columns=['voltage_level_id', 'connectable_bus_id', 'p0', 'q0'])
        nodes = self._analyser.select_nodes(
            qtile=kwargs['sensitivity'], side='LOWER')
        selected_nodes = np.random.choice(
            nodes, kwargs['nb_fakes'], replace=False)

        def _get_random_bus(vl_id):
            buses = self._net.net_method(
                'get_bus_breaker_topology')(vl_id).buses
            bus_id = np.random.choice(buses.index)
            return bus_id

        loads: pd.DataFrame = self._net.net_method('get_loads')()
        avg_p0 = loads['p0'].mean()
        rng_p0 = loads['p0'].max() - loads['p0'].min()
        avg_q0 = loads['q0'].mean()
        rng_q0 = loads['q0'].max() - loads['q0'].min()

        for n in selected_nodes:
            vl_df: pd.DataFrame = self._net.net_method(
                'get_voltage_levels')()
            sub_vl: pd.Series = vl_df[vl_df['substation_id'] == n]['nominal_v']
            bus_id = _get_random_bus(sub_vl.idxmin())
            load_id = f"FL_{bus_id}"

            res_df.loc[load_id] = [
                sub_vl.idxmin(),
                bus_id,
                avg_p0 + rd.uniform(-rng_p0, rng_p0),
                avg_q0 + rd.uniform(-rng_q0, rng_q0)
            ]

        self._net.create_loads(res_df)

    def _create_fake_lines(self, **kwargs):
        """
            Create the fake lines.

            Accepted Kwargs
            ---------------
            sensitivity: float
                The proportion of nodes considered for the creation.
            nb_fakes: int
                The number of fake elements to create.
        """

        res_df = pd.DataFrame()
        pairs = list(combinations(self._analyser.select_nodes(
            qtile=kwargs['sensitivity'], side='LOWER'), 2))
        selected_pairs = set()

        while len(selected_pairs) < kwargs['nb_fakes']:
            pair = rd.choice(pairs)
            if not self._net.graph_method('has_edge')(*pair) and pair not in selected_pairs:
                selected_pairs.add(pair)
                line_id, line_data = self._create_fake_line(*pair)
                res_df[line_id] = line_data
        self._net.create_lines(res_df.transpose())

    def _create_fake_line(self, s1_id: str, s2_id: str, type: str = 'UG1') -> tuple[str, dict[str, Any]]:

        def _get_lowest_common_vl() -> tuple[str, str]:
            vl_df: pd.DataFrame = self._net.net_method(
                'get_voltage_levels')()
            s1_vl = vl_df[vl_df['substation_id'] == s1_id]['nominal_v']
            s2_vl = vl_df[vl_df['substation_id'] == s2_id]['nominal_v']
            common_val = min(set(s1_vl) & set(s2_vl))

            idx1 = s1_vl[s1_vl == common_val].index[0]
            idx2 = s2_vl[s2_vl == common_val].index[0]
            return (idx1, idx2)

        vl1_id, vl2_id = _get_lowest_common_vl()

        data = {
            'voltage_level1_id': vl1_id, 'voltage_level2_id': vl2_id,
            'g1': 0.0, 'b1': 0.0, 'g2': 0.0, 'b2': 0.0
        }

        def _get_random_bus(vl_id):
            buses = self._net.net_method(
                'get_bus_breaker_topology')(vl_id).buses
            bus_id = np.random.choice(buses.index)
            return bus_id

        def _haversine(lat1, lon1, lat2, lon2):
            R = 6371  # Radius of Earth in kilometers
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

            sin_dlat = np.sin((lat2 - lat1) / 2)**2
            sin_dlon = np.sin((lon2 - lon1) / 2)**2
            a = sin_dlat + np.cos(lat1) * np.cos(lat2) * sin_dlon
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
            distance = R * c
            return distance

        bus1_id = _get_random_bus(vl1_id)
        bus2_id = _get_random_bus(vl2_id)
        data['connectable_bus1_id'] = bus1_id
        data['connectable_bus2_id'] = bus2_id

        positions: pd.DataFrame = self._net.net_method(
            'get_extensions')('substationPosition')
        lat1, lon1 = positions.loc[s1_id]
        lat2, lon2 = positions.loc[s2_id]
        length = _haversine(lat1, lon1, lat2, lon2)

        line_id = f"{type}_{bus1_id}_{bus2_id}"
        data['r'] = LINE_DATA.loc[type, 'r_ohm_per_km']*length
        data['x'] = LINE_DATA.loc[type, 'x_ohm_per_km']*length

        return line_id, data

    def _create_fake_substations(self, nb_fakes: int, nominal_v: float, nb_buses: int, **kwargs):
        positions: pd.DataFrame = self._net.net_method(
            'get_extensions')('substationPosition')
        avg_lat = positions['latitude'].mean()
        rng_lat = positions['latitude'].max() - positions['latitude'].min()
        avg_long = positions['longitude'].mean()
        rng_long = positions['longitude'].max() - positions['longitude'].min()

        subs_df = pd.DataFrame(columns=['name'])
        pos_df = pd.DataFrame(columns=['latitude', 'longitude'])
        vl_df = pd.DataFrame(columns=[
                             'substation_id', 'name', 'topology_kind', 'nominal_v', 'low_voltage_limit', 'high_voltage_limit'])
        bus_df = pd.DataFrame(columns=['voltage_level_id', 'name'])

        # 1 VL and nb_buses per substation for the moment
        for s in range(nb_fakes):
            sub_id = f"FS{s:02d}"
            subs_df.loc[sub_id] = f"Fake Substation {s:02d}"
            pos_df.loc[sub_id] = [
                avg_lat + np.random.uniform(-rng_lat, rng_lat), avg_long + np.random.uniform(-rng_long, rng_long)]
            vl_id = f"FS{s:02d}_VL00"
            vl_df.loc[vl_id] = [
                sub_id, f"Fake VL {s:02d}", 'BUS_BREAKER', nominal_v, 0.9*nominal_v, 1.1*nominal_v]
            for b in range(int(nb_buses)):
                bus_id = f"FS{s:02d}_VL00_B{b:02d}"
                bus_df.loc[bus_id] = [
                    vl_id, f"Fake Bus {s*int(nb_buses)+b:02d}"]

        self._net.create_compartments(subs_df, pos_df, vl_df, bus_df)

    # def create_fakes_from_params(self, folder) -> None:
    #     for fname in os.listdir(folder):
    #         if fname.endswith('creation.csv'):
    #             elt_name = fname.split('_')[0]
    #             creator = getattr(self._net, f'create_{elt_name}s')
    #             elts_to_create = pd.read_csv(
    #                 f'{folder}/{elt_name}_creation.csv', index_col='id')
    #             creator(elts_to_create)


if __name__ == '__main__':
    network = ObfNetwork.load('data/CIGRE_LV_3.zip', 'CIGRE')

    gen_params = pd.DataFrame(
        {'elt_name': ['line', 'load'], 'nb_fakes': [1, 1], 'sensitivity': [0.9, 0.5]})
    generator = FakesGenerator(network, NetworkAnalyser(network), gen_params)
    generator.create_fake_elts()
    print(network._net.get_lines())
