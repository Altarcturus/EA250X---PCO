import os
import numpy as np
import pandas as pd
import pypowsybl.network as nw

from typing import Any
from copy import deepcopy
from TopologyGraph import Network
from SimUtils import get_real_bus_id, get_x_from_r
from old.ScenarioState_v2 import ScenarioState

COLS_TO_KEEP = {
    'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
    'load': ['voltage_level_id', 'bus_id', 'p0', 'q0'],
    'generator': ['voltage_level_id', 'bus_id', 'max_p', 'min_p', 'target_p', 'target_q', 'target_v', 'rated_s', 'voltage_regulator_on']
}


class Obfucsator:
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

    # def remove_fakes(self, folder) -> None:
    #     for fname in os.listdir(folder):
    #         if fname.endswith('creation.csv'):
    #             elt_name = fname.split('_')[0]
    #             elts_to_remove = list(pd.read_csv(
    #                 f'{folder}/{elt_name}_creation.csv', index_col='id').index)
    #             self.net.remove_elements(elts_to_remove)

    def apply_state(self, state: ScenarioState) -> None:
        self.state = state
        variant = self.state.get_key()
        self.net.clone_variant('InitialState', variant)
        self.net.set_working_variant(variant)

        # Connecting the selected fake elements
        self._update_connections()

        # Creating the noisy elements
        self._create_noisy_elts()

    def apply_noise(self) -> nw.Network:
        n_params = self.state.get_val_mod()
        for elt_name, params in n_params.groupby('elt_name'):
            df: pd.DataFrame = deepcopy(
                getattr(self.net, f'get_{elt_name}s')())

            df = df.loc[df.index.str.endswith('_N')]

            if len(df) > 0:
                for _, row in params.iterrows():
                    loc = np.random.normal(row.avg_loc, row.stdev_loc)/100
                    scale = np.random.normal(
                        row.avg_scale, row.stdev_scale)/100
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

    def remove_state(self) -> None:
        n_params = self.state.get_val_mod()
        for elt_name, params in n_params.groupby('elt_name'):
            # Removing the noisy elements and going back to the InitialState network
            n_idx = [f"{idx}_N" for idx in getattr(
                self.net, f'get_{elt_name}s')().index]
            self.net.remove_elements(n_idx)
        self.net.set_working_variant('InitialState')
        self.net.remove_variant(self.state.get_key())
        # Need to reinitialise the state here

    def _update_connections(self):
        for _, row in self.state.get_top_mod().iterrows():
            # row.action is either connect or disconnect
            getattr(self.net, row.action)(row.elt_id)

    def _create_noisy_elts(self) -> None:
        for elt_name in self.state.get_val_mod().elt_name.unique():
            df: pd.DataFrame = deepcopy(
                getattr(self.net, f'get_{elt_name}s')())

            # df = df.loc[df.index.isin(sel_idx)]
            df = df[COLS_TO_KEEP[elt_name]]

            for col in df.columns[df.columns.str.startswith('bus')]:
                df[col] = df[col].map(lambda b: get_real_bus_id(b, self.net))
            df.index = df.index.map(lambda i: f'{i}_N')

            getattr(self.net, f"create_{elt_name}s")(df)

            for nid in df.index:
                self.net.disconnect(nid[:-2])
