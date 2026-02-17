import logging
import numpy as np
import pandas as pd
import random as rd

from pathlib import Path
from itertools import combinations
from typing import Any, Dict, List, Optional, Set, Union
from abstract.DistanceMeasuring import DMU
from entity.MeasuringUnits import CapacityMU, CentralityMU, NoiseMU
from entity.ObfScenario import ScenarioState
from entity.ObfNetwork import ObfNetwork, ElementType, NetAction

# Extracted from the PandaPower package source code
LINE_DATA = pd.DataFrame({
    'c_nf_per_km': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'r_ohm_per_km': [0.162, 0.2647, 0.822, 0.4917, 1.3207, 2.0167],
    'x_ohm_per_km': [0.0832, 0.0823, 0.0847, 0.2847, 0.321, 0.3343],
    'max_i_ka': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    'type': ['cs', 'cs', 'cs', 'ol', 'ol', 'ol']}, index=pd.Index(['UG1', 'UG2', 'UG3', 'OH1', 'OH2', 'OH3'], name='id'))

COLS_TO_KEEP = {
    ElementType.LINE: ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
    ElementType.LOAD: ['voltage_level_id', 'bus_id', 'p0', 'q0'],
    ElementType.GENERATOR: ['voltage_level_id', 'bus_id', 'max_p', 'min_p',
                            'target_p', 'target_q', 'target_v', 'rated_s', 'voltage_regulator_on']
}

logger = logging.getLogger('Logger')


class Obfuscator:
    """
    Class for obfuscating network elements.

    This class handles topology changes and noise addition to the network.

    Attributes:
        net (ObfNetwork): The network to obfuscate.
        _cap_mu (CapacityMU): Capacity measuring unit.
        _ctr_mu (CentralityMU): Centrality measuring unit.
        _noise_mu (NoiseMU): Noise measuring unit.
        _init_state (Optional[ScenarioState]): Initial state.
        _curr_state (Optional[ScenarioState]): Current state.
    """

    # Public
    net: ObfNetwork

    # Private
    _cap_mu: CapacityMU
    _ctr_mu: CentralityMU
    _noise_mu: NoiseMU
    _init_state: Optional[ScenarioState]
    _curr_state: Optional[ScenarioState]

    def __init__(self, net: ObfNetwork, cap_mu: CapacityMU, ctr_mu: CentralityMU, noise_mu: NoiseMU, init_state: Optional[ScenarioState] = None) -> None:
        """Initialize the Obfuscator.

        Args:
            net (ObfNetwork): The network to obfuscate.
            cap_mu (CapacityMU): Capacity measuring unit.
            ctr_mu (CentralityMU): Centrality measuring unit.
            noise_mu (NoiseMU): Noise measuring unit.
            init_state (Optional[ScenarioState], optional): Initial state. Defaults to None.
        """
        self.net = net
        self._cap_mu = cap_mu
        self._ctr_mu = ctr_mu
        self._noise_mu = noise_mu
        self._init_state = init_state
        self._curr_state = init_state

    @property
    def state(self) -> ScenarioState:
        if self._curr_state is None:
            raise AttributeError('The state has not been initialized.')
        return self._curr_state

    @state.setter
    def state(self, state: ScenarioState) -> None:
        if self._init_state is None:
            print('Initializing state')
            self._init_state = state
        self._curr_state = state

    def reset_observers(self) -> None:
        self._cap_mu.reset_init()
        self._noise_mu.reset_init()
        self._ctr_mu.reset_init()

    def apply_state(self, state_flag: str = 'BOTH', results: bool = True) -> Union[Dict[str, float], None]:
        """
            Apply a ScenarioState to the network by creating a variant and applying topology/noise.
            Returns the results regarding the distances induced by the modifications.
            If an exception occurs, the network is restored to InitialState and the exception re-raised.
        """

        variant = self.state.get_key()
        try:
            self.net.clone_variant(
                'InitialState', variant, overwrite=False)
            match state_flag:
                case 'TOPO':
                    # Connecting the selected fake elements
                    self._update_topo()
                    if results:
                        return self._ctr_mu.distance
                case 'NOISE':
                    # Creating the noisy elements
                    self._add_noisy_elts()
                    if results:
                        return self._noise_mu.distance
                case _:
                    # Running both modifications at the same time
                    self._update_topo()
                    self._add_noisy_elts()
                    if results:
                        return self._ctr_mu.distance | self._noise_mu.distance
        except Exception:
            try:
                self.net.remove_variant(variant)
            except Exception as e:
                logger.exception(
                    f"Failed to cleanup variant after error: {e}")
            raise

    def apply_noise(self) -> Dict[str, float]:
        """
            Apply random perturbations to the fake ('_N' suffixed) elements according to state.noise_params.
            Returns the results regarding capacity distance.
        """

        for elt_name, params in self.state.noise_params.groupby('elt_name'):

            df: pd.DataFrame = self.net.net_method(
                f'get_{elt_name}s')().copy()

            df = df.loc[df.index.str.endswith('_N')]
            if df.empty:
                continue

            for _, row in params.iterrows():
                loc = row.avg_pct/100
                scale = row.scale_pct/100
                # Line length is specific because not stored directly
                if row.elt_name == 'line' and row.arg_name == 'length':
                    ratios = df['x'] / df['r']
                    df['r'] = df['r'].apply(
                        lambda x: x + np.random.laplace(x*loc, abs(x*loc*scale)))
                    df['x'] = df['r'] * ratios
                    self.net.net_method(f'update_{elt_name}s')(df[['r', 'x']])
                else:
                    df[row.arg_name] = df[row.arg_name].apply(
                        lambda x: x + np.random.laplace(x*loc, abs(x*loc*scale)))
                    self.net.net_method(
                        f'update_{elt_name}s')(pd.DataFrame(df[row.arg_name]))

        return self._cap_mu.distance

    def get_obf_mag(self) -> float:

        assert self._init_state is not None

        topo_dist = DMU.minkowski(
            self._init_state.selections['connected'], self.state.selections['connected'], p=1
        )
        # noise_dist = sum(
        #     self.state.selections['noisy'])/len(self.state.selections)
        noise_dist = DMU.minkowski(
            self._init_state.selections['noisy'], self.state.selections['noisy'], p=1
        )
        noise_mag = self.state.noise_params.avg_pct.mean()/100

        # print(topo_dist, ' -- ', noise_dist, ' -- ', noise_mag)

        return (1/2) * (topo_dist + noise_dist * np.sqrt(noise_mag))

    def remove_state(self, topo_only: bool = False) -> None:
        """
            Remove elements that were created by the scenario (noisy elements suffixed with _N)
            and remove the scenario variant, restoring InitialState.
        """

        if not topo_only:
            # Removing the noisy elements and going back to the InitialState network
            def noise_map(d: Dict[ElementType, Set[str]]) -> Dict[ElementType, Set[str]]:
                res = d.copy()
                for k, s in res.items():
                    res[k] = set(map(lambda x: f"{x}_N", s))
                return res

            noisy_ids = noise_map(self.state.get_selection('noisy'))
            self.net.modify(noisy_ids, NetAction.REMOVE)

        self.net.remove_variant(self.state.get_key())
        # Need to reinitialise the state here, maybe

    def _update_topo(self) -> None:
        """
            Connect or disconnect elements based on the state's selections.
        """

        choices = self.state.get_selection('connected')
        self.net.modify(choices, NetAction.CONNECT)
        choices = self.state.get_selection('connected', False)
        self.net.modify(choices, NetAction.DISCONNECT)

    def _add_noisy_elts(self) -> None:
        sel_idx = self.state.get_selection('noisy')
        base_elts = {}

        for etype in ElementType:
            df: pd.DataFrame = self.net.net_method(
                f'get_{etype.value}s')().copy()
            df = df.loc[df.index.isin(sel_idx.get(etype, set()))]
            df = df[COLS_TO_KEEP[etype]]

            for col in df.columns[df.columns.str.startswith('bus')]:
                df[col] = df[col].map(
                    lambda b: self.net.get_real_bus_id(b))

            base_elts[etype] = set(df.index)

            df.index = df.index.map(lambda i: f'{i}_N')
            self.net.net_method(f'create_{etype.value}s')(df)

        self.net.modify(base_elts, NetAction.DISCONNECT)

    def select_nodes(self, qtile: float = 0.5, side: str = 'LOWER', nb: int = 0) -> List[str]:
        """
            Analyse the topology to select a number of nodes that fulfill the requirements
        """

        avg_kpis = self._ctr_mu.magnitude.mean(axis=1)
        cutoff = avg_kpis.quantile(q=qtile)

        if side == 'LOWER':
            sel_node = avg_kpis[avg_kpis <= cutoff]
        elif side == 'UPPER':
            sel_node = avg_kpis[avg_kpis >= cutoff]
        else:
            raise ValueError(
                f"{side} is not a recognised option for the side parameter")

        if nb > 0 and nb <= len(sel_node):
            return sel_node.sample(nb, replace=False).index.to_list()
        else:
            return sel_node.index.to_list()

    def choose_topo_flips(self, base_nodes: Set[str], nb_flips: int = 1) -> Dict[ElementType, Set[str]]:
        """
            Choose a list of topological elements to flip, i.e. connect if disconnected or the opposite.
            The flips must keep the network's connectivity.
            To do so, select nodes in the network through centralities, and flip random edges around them.
        """

        def _check_flips(elts: Dict[ElementType, Set[str]]) -> bool:
            current_var = self.net.net_method('get_working_variant_id')()
            self.net.clone_variant(current_var, 'Flips_Check')

            self.net.flip(elts)
            res = self.net.connectivity_check(base_nodes)
            # and self.net.radiality_check() if radial network is needed as output

            self.net.remove_variant('Flips_Check', current_var)
            return res

        while True:
            chosen_dict = {k: set() for k in ElementType}
            for _ in range(nb_flips):
                while True:
                    sub_id = self.select_nodes(nb=1)[0]
                    tmp = self._substation_elts(sub_id, False)
                    if (tmp not in list(chosen_dict.items())) and (tmp is not None):
                        break
                chosen_dict[tmp[0]].add(tmp[1])
            if _check_flips(chosen_dict):
                return chosen_dict

    def _substation_elts(self, sub_id: str, connected_only: bool) -> Union[tuple[ElementType, str], None]:
        """
            Get all the elements that are existing at the specified voltage level.
            If connected_only is True, only get the energised elements.
        """

        res = {k: set() for k in ElementType}
        vl_ids: pd.DataFrame = self.net.net_method('get_voltage_levels')()
        filtered_vl = vl_ids[vl_ids['substation_id'] == sub_id].index.to_list()

        for etype in ElementType:
            df: pd.DataFrame = self.net.net_method(
                f'get_{etype.value}s')().copy()
            vl_cols = df.columns[df.columns.str.startswith('voltage_level')]
            mask = (df[vl_cols].isin(filtered_vl)).any(axis=1)
            if connected_only:
                connected_cols = df.columns[df.columns.str.startswith(
                    'connected')]
                mask = mask & df[connected_cols].all(axis=1)
            res[etype].update(df.index[mask].unique())
        all_elts = [(k, v) for k, values in res.items() for v in values]
        return rd.choice(all_elts) if len(all_elts) > 0 else None

    # CHECK IF GOOD TO KEEP SOME FILTERING ON NOISE FLIPS

    def choose_noise_flips(self, nb_flips: int = 1) -> Dict[ElementType, Set[str]]:
        chosen = {k: set() for k in ElementType}
        for _ in range(nb_flips):
            vl_id = self.select_nodes(qtile=0.8, nb=1)[0]
            new_choice = self._substation_elts(vl_id, True)
            if new_choice is not None:
                chosen[new_choice[0]].add(new_choice[1])
        return chosen

    def create_fake_elts(self, gen_params: pd.DataFrame) -> None:
        """
            Create all the fake elements from the generation params.
        """

        for _, row in gen_params.iterrows():
            getattr(self, f"_create_fake_{row.elt_name}s")(**row)

    def _create_fake_loads(self, **kwargs) -> None:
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
        nodes = self.select_nodes(
            qtile=kwargs['sensitivity'], side='LOWER')
        selected_nodes = np.random.choice(
            nodes, kwargs['nb_fakes'])

        def _get_random_bus(vl_id):
            buses = self.net.net_method(
                'get_bus_breaker_topology')(vl_id).buses
            bus_id = np.random.choice(buses.index)
            return bus_id

        loads: pd.DataFrame = self.net.net_method('get_loads')()
        avg_p0 = loads['p0'].mean()
        rng_p0 = loads['p0'].max() - loads['p0'].min()
        avg_q0 = loads['q0'].mean()
        rng_q0 = loads['q0'].max() - loads['q0'].min()

        for n in selected_nodes:
            vl_df: pd.DataFrame = self.net.net_method(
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

        self.net.create_loads(res_df)

    def _create_fake_lines(self, **kwargs) -> None:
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
        pairs = list(combinations(self.select_nodes(
            qtile=kwargs['sensitivity'], side='LOWER'), 2))
        selected_pairs = set()

        while len(selected_pairs) < kwargs['nb_fakes']:
            pair = rd.choice(pairs)
            if not self.net.graph_method('has_edge')(*pair) and pair not in selected_pairs:
                selected_pairs.add(pair)
                line_id, line_data = self._create_fake_line(*pair)
                res_df[line_id] = line_data
        self.net.create_lines(res_df.transpose())

    def _create_fake_line(self, s1_id: str, s2_id: str, type: str = 'UG1') -> tuple[str, dict[str, Any]]:

        def _get_lowest_common_vl() -> tuple[str, str]:
            vl_df: pd.DataFrame = self.net.net_method(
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
            buses = self.net.net_method(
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

        positions: pd.DataFrame = self.net.net_method(
            'get_extensions')('substationPosition')
        lat1, lon1 = positions.loc[s1_id]
        lat2, lon2 = positions.loc[s2_id]
        length = _haversine(lat1, lon1, lat2, lon2)

        line_id = f"{type}_{bus1_id}_{bus2_id}"
        data['r'] = LINE_DATA.loc[type, 'r_ohm_per_km']*length
        data['x'] = LINE_DATA.loc[type, 'x_ohm_per_km']*length

        return line_id, data

    def _create_fake_substations(self, nb_fakes: int, nominal_v: float, nb_buses: int, **kwargs) -> None:
        positions: pd.DataFrame = self.net.net_method(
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

        self.net.create_compartments(subs_df, pos_df, vl_df, bus_df)

    def save_current_net(self, folder: Union[str, Path]) -> None:
        print(self.net)
        self.net.save(folder)
