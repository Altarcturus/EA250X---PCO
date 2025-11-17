import os
import random
import logging
import numpy as np
import pandas as pd
import pypowsybl.network as nw

from typing import Any, Optional
from copy import deepcopy
from SimUtils import get_real_bus_id
from ScenarioState import ScenarioState
from itertools import combinations
from TopologyGraph import TopologyGraph
from ScenarioGraph import ScenarioGraph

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


class Obfuscator:
    net: nw.Network
    state: ScenarioState
    n_params: pd.DataFrame

    def __init__(self, net: nw.Network) -> None:
        self.net = net

    def create_fake_elts(self, params: pd.DataFrame):
        for _, row in params.iterrows():
            if row.elt_name == 'line':
                self._create_fake_lines(row.nb_fakes, row.sensitivity)

    def _create_fake_lines(self, nb_lines: int, sensitivity: float, type: str = 'UG1') -> None:
        topo_graph = ScenarioGraph(self.net)
        res_df = pd.DataFrame()
        pairs = list(combinations(topo_graph.select_vl(
            qtile=sensitivity, side='LOWER'), 2))
        selected_pairs = set()

        while len(selected_pairs) < nb_lines:
            pair = random.choice(pairs)
            if not topo_graph.graph.has_edge(*pair) and pair not in selected_pairs:
                selected_pairs.add(pair)
                line_id, line_data = self._create_fake_line(*pair, type)
                res_df[line_id] = line_data

        self.net.create_lines(res_df.transpose())

    def _create_fake_line(self, vl1_id: str, vl2_id: str, type: str = 'UG1') -> tuple[str, dict[str, Any]]:
        data = {
            'voltage_level1_id': vl1_id, 'voltage_level2_id': vl2_id,
            'g1': 0.0, 'b1': 0.0, 'g2': 0.0, 'b2': 0.0
        }

        def _get_substation_and_random_bus(vl_id):
            buses = self.net.get_bus_breaker_topology(vl_id).buses
            bus_id = np.random.choice(buses.index)
            sub_id = self.net.get_voltage_levels().loc[vl_id, 'substation_id']
            return bus_id, sub_id

        def _haversine(lat1, lon1, lat2, lon2):
            R = 6371  # Radius of Earth in kilometers
            lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

            sin_dlat = np.sin((lat2 - lat1) / 2)**2
            sin_dlon = np.sin((lon2 - lon1) / 2)**2
            a = sin_dlat + np.cos(lat1) * np.cos(lat2) * sin_dlon
            c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
            distance = R * c
            return distance

        bus1_id, sub1 = _get_substation_and_random_bus(vl1_id)
        bus2_id, sub2 = _get_substation_and_random_bus(vl2_id)
        data['connectable_bus1_id'] = bus1_id
        data['connectable_bus2_id'] = bus2_id

        positions = self.net.get_extensions('substationPosition')
        lat1, lon1 = positions.loc[sub1]
        lat2, lon2 = positions.loc[sub2]
        length = _haversine(lat1, lon1, lat2, lon2)

        line_id = f"{type}_{bus1_id}_{bus2_id}"
        data['r'] = LINE_DATA.loc[type, 'r_ohm_per_km']*length
        data['x'] = LINE_DATA.loc[type, 'x_ohm_per_km']*length

        return line_id, data

    def create_fakes_from_params(self, folder) -> None:
        for fname in os.listdir(folder):
            if fname.endswith('creation.csv'):
                elt_name = fname.split('_')[0]
                creator = getattr(self.net, f'create_{elt_name}s')
                elts_to_create = pd.read_csv(
                    f'{folder}/{elt_name}_creation.csv', index_col='id')
                creator(elts_to_create)

    def obf_pipeline(self, state, obf_fct, *args, **kwargs):
        # Let's see if this is useful ?
        self.apply_state(state)
        try:
            result = obf_fct(*args, **kwargs)
        finally:
            self.remove_state()
        return result

    # def apply_state(self, state: ScenarioState, topo_only: bool = False) -> None:
    #     """
    #         Apply a ScenarioState to the network by creating a variant and applying topology/noise
    #         If an exception occurs, the network is restored to InitialState and the exception re-raised.
    #     """

    #     self.state = state
    #     variant = self.state.get_key()
    #     self.net.clone_variant('InitialState', variant)
    #     try:
    #         logger.debug(f"Applying state variant {variant}")
    #         self.net.set_working_variant(variant)

    #         # Connecting the selected fake elements
    #         self._update_connections()

    #         if not topo_only:
    #             # Creating the noisy elements
    #             self._create_noisy_elts()
    #     except Exception:
    #         try:
    #             self.net.set_working_variant('InitialState')
    #             self.net.remove_variant(variant)
    #         except Exception as e:
    #             logger.warning(f"Failed to cleanup variant after error: {e}")
    #         raise

    def load_state(self, state: ScenarioState):
        self.state = state

    def apply_state(self, state_flag: str) -> None:
        """
            Apply a ScenarioState to the network by creating a variant and applying topology/noise
            If an exception occurs, the network is restored to InitialState and the exception re-raised.
        """

        variant = self.state.get_key()
        try:
            self.net.clone_variant(
                'InitialState', variant, may_overwrite=False)
        except Exception:
            logger.info(
                f"The variant {variant} already exists, switching to it.")
        finally:
            try:
                logger.debug(f"Applying state variant {variant}")
                self.net.set_working_variant(variant)

                match state_flag:
                    case 'TOPO':
                        # Connecting the selected fake elements
                        self._update_connections()
                    case 'NOISE':
                        # Creating the noisy elements
                        self._create_noisy_elts()
                    case _:
                        # Running both modifications at the same time
                        self._update_connections()
                        self._create_noisy_elts()
            except Exception:
                try:
                    self.net.set_working_variant('InitialState')
                    self.net.remove_variant(variant)
                except Exception as e:
                    logger.warning(
                        f"Failed to cleanup variant after error: {e}")
                raise

    def apply_noise(self) -> nw.Network:
        """
            Apply random perturbations to the fake ('_N' suffixed) elements according to state.noise_params.
            Returns the network with updates applied.
        """
        n_params = self.state.noise_params
        for elt_name, params in n_params.groupby('elt_name'):
            df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')().copy()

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
                        lambda x: x + np.random.laplace(x*loc, x*loc*scale))
                    df['x'] = df['r'] * ratios
                    df = df[['r', 'x']]
                else:
                    df[row.arg_name] = df[row.arg_name].apply(
                        lambda x: x + np.random.laplace(x*loc, x*loc*scale))
                    df = pd.DataFrame(df[row.arg_name])
            getattr(self.net, f'update_{elt_name}s')(df)

        return self.net

    def remove_state(self, topo_only: bool = False) -> None:
        """
            Remove elements that were created by the scenario (noisy elements suffixed with _N)
            and remove the scenario variant, restoring InitialState.
        """
        variant = self.state.get_key()
        try:
            if not topo_only:
                # Removing the noisy elements and going back to the InitialState network
                n_idx = [f"{idx}_N" for idx in self.state.get_noisy()]
                self.net.remove_elements(n_idx)
            self.net.set_working_variant('InitialState')
            self.net.remove_variant(self.state.get_key())
        except Exception as e:
            logger.warning(f"Error while removing state {variant}: {e}")
            # best-effort restore
            try:
                self.net.set_working_variant('InitialState')
            except Exception:
                logger.exception("Failed to restore InitialState")
        # Need to reinitialise the state here, maybe

    def _update_connections(self):
        """
            Connect or disconnect elements based on the state's selections.
        """
        choices = self.state.selections['connected']
        for idx in choices.index:
            elt_id = idx[1]
            if choices.loc[idx]:
                self.net.connect(str(elt_id))
            else:
                self.net.disconnect(str(elt_id))

    def _create_noisy_elts(self) -> None:
        n_params = self.state.noise_params
        sel_idx = self.state.get_noisy()
        for elt_name in n_params.elt_name.unique():
            df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')().copy()

            df = df.loc[df.index.isin(sel_idx)]
            df = df[COLS_TO_KEEP[elt_name]]

            for col in df.columns[df.columns.str.startswith('bus')]:
                df[col] = df[col].map(lambda b: get_real_bus_id(b, self.net))
            df.index = df.index.map(lambda i: f'{i}_N')
            getattr(self.net, f"create_{elt_name}s")(df)

        for nid in sel_idx:
            self.net.disconnect(nid)
