import os
import logging
import numpy as np
import pandas as pd
import pypowsybl.network as nw

from typing import Any
from copy import deepcopy
from SimUtils import get_real_bus_id, get_x_from_r
from ScenarioState import ScenarioState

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

    def create_fakes(self, folder) -> None:
        for fname in os.listdir(folder):
            if fname.endswith('creation.csv'):
                elt_name = fname.split('_')[0]
                creator = getattr(self.net, f'create_{elt_name}s')
                elts_to_create = pd.read_csv(
                    f'{folder}/{elt_name}_creation.csv', index_col='id')
                creator(elts_to_create)

    def apply_state(self, state: ScenarioState, topo_only: bool = False) -> None:
        """
            Apply a ScenarioState to the network by creating a variant and applying topology/noise
            If an exception occurs, the network is restored to InitialState and the exception re-raised.
        """

        self.state = state
        variant = self.state.get_key()
        self.net.clone_variant('InitialState', variant)
        try:
            logger.debug(f"Applying state variant {variant}")
            self.net.set_working_variant(variant)

            # Connecting the selected fake elements
            self._update_connections()

            if not topo_only:
                # Creating the noisy elements
                self._create_noisy_elts()
        except Exception:
            try:
                self.net.set_working_variant('InitialState')
                self.net.remove_variant(variant)
            except Exception as e:
                logger.warning(f"Failed to cleanup variant after error: {e}")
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
                scale = row.scale/100
                # Line length is specific because not stored directly
                if row.elt_name == 'line' and row.arg_name == 'length':
                    df['r'] = df['r'].apply(
                        lambda x: x + np.random.laplace(x*loc, x*loc*scale))
                    df['x'] = df.apply(get_x_from_r, axis=1)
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
