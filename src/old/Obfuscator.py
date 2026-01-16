import os
import random
import logging
import numpy as np
import pandas as pd

from typing import Any, Dict, Optional, Iterable, Mapping, Set
from SimUtils import get_real_bus_id
from ScenarioState import ScenarioState
from Network import ObfNetwork, ElementType, NetAction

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

    _net: ObfNetwork
    _state: Optional[ScenarioState]

    def __init__(self, net: ObfNetwork) -> None:
        self._net = net
        self._state = None

    @property
    def state(self) -> ScenarioState:
        if self._state is None:
            raise ValueError("ScenarioState must be loaded.")
        return self._state

    @state.setter
    def state(self, state: ScenarioState) -> None:
        self._state = state

    def apply_state(self, state_flag: str = 'BOTH') -> None:
        """
            Apply a ScenarioState to the network by creating a variant and applying topology/noise
            If an exception occurs, the network is restored to InitialState and the exception re-raised.
        """

        variant = self.state.get_key()
        try:
            self._net.clone_variant(
                'InitialState', variant, overwrite=False)
            match state_flag:
                case 'TOPO':
                    # Connecting the selected fake elements
                    self._update_topo()
                case 'NOISE':
                    # Creating the noisy elements
                    self._add_noisy_elts()
                case _:
                    # Running both modifications at the same time
                    self._update_topo()
                    self._add_noisy_elts()
        except Exception:
            try:
                self._net.remove_variant(variant)
            except Exception as e:
                logger.exception(
                    f"Failed to cleanup variant after error: {e}")
            raise

    def apply_noise(self) -> ObfNetwork:
        """
            Apply random perturbations to the fake ('_N' suffixed) elements according to state.noise_params.
            Returns the network with updates applied.
        """

        for elt_name, params in self.state.noise_params.groupby('elt_name'):
            # df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')().copy()
            df: pd.DataFrame = self._net.net_method(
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
                    self._net.net_method(f'update_{elt_name}s')(df[['r', 'x']])
                else:
                    df[row.arg_name] = df[row.arg_name].apply(
                        lambda x: x + np.random.laplace(x*loc, abs(x*loc*scale)))
                    self._net.net_method(
                        f'update_{elt_name}s')(pd.DataFrame(df[row.arg_name]))
            # self._net.net_method(f'update_{elt_name}s')(df)

        return self._net

    def remove_state(self, topo_only: bool = False) -> None:
        """
            Remove elements that were created by the scenario (noisy elements suffixed with _N)
            and remove the scenario variant, restoring InitialState.
        """

        state = self.state
        if not topo_only:
            # Removing the noisy elements and going back to the InitialState network
            def noise_map(d: Dict[ElementType, Set[str]]) -> Dict[ElementType, Set[str]]:
                res = d.copy()
                for k, s in res.items():
                    res[k] = set(map(lambda x: f"{x}_N", s))
                return res

            noisy_ids = noise_map(state.get_selection('noisy'))
            self._net.modify(noisy_ids, NetAction.REMOVE)
            # self.net.remove_elts(noisy_ids)

        self._net.remove_variant(state.get_key())
        # Need to reinitialise the state here, maybe

    def _update_topo(self):
        """
            Connect or disconnect elements based on the state's selections.
        """

        state = self.state
        choices = state.get_selection('connected')
        self._net.modify(choices, NetAction.CONNECT)
        choices = state.get_selection('connected', False)
        self._net.modify(choices, NetAction.DISCONNECT)

    def _add_noisy_elts(self) -> None:
        sel_idx = self.state.get_selection('noisy')
        base_elts = {}

        for etype in ElementType:
            df: pd.DataFrame = self._net.net_method(
                f'get_{etype.value}s')().copy()
            df = df.loc[df.index.isin(sel_idx.get(etype, set()))]
            df = df[COLS_TO_KEEP[etype]]

            for col in df.columns[df.columns.str.startswith('bus')]:
                df[col] = df[col].map(
                    lambda b: get_real_bus_id(b, self._net._net))

            base_elts[etype] = set(df.index)

            df.index = df.index.map(lambda i: f'{i}_N')
            self._net.net_method(f'create_{etype.value}s')(df)

        self._net.modify(base_elts, NetAction.DISCONNECT)


if __name__ == '__main__':
    network = ObfNetwork.load('data/CIGRE_LV_3.zip', 'CIGRE')
    obfuscator = Obfuscator(network)

    noise_params = pd.DataFrame(
        {'elt_name': ['line', 'load'], 'arg_name': ['length', 'p0'], 'avg_pct': [10.0, 10.0], 'scale_pct': [1.0, 1.0]})
    state = ScenarioState.from_net(network, noise_params)

    obfuscator.state = state
    obfuscator.apply_state('TOPO')
    obfuscator.remove_state(True)
