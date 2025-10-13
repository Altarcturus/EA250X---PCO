import pandas as pd

import pypowsybl as pp
import matplotlib.pyplot as plt

from old.utils import minkowski_rel


class SimulationData:
    def __init__(self) -> None:
        self.modifications = pd.DataFrame(
            columns=['scenario_id', 'modif_name', 'elt_name', 'elt_id'],
            index=pd.RangeIndex(0, name='modifications'),
            dtype=str)
        self.movements = pd.DataFrame(
            columns=['scenario_id', 'elt_name',
                     'elt_id', 'from_bus_id', 'to_bus_id'],
            index=pd.RangeIndex(0, name='movements'),
            dtype=str)
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale'],
            index=pd.RangeIndex(0, name='noise_params')
        )
        self.check_values = {
            'load': ['p', 'q', 'i'],
            'line': ['r', 'x', 'p1', 'q1', 'i1', 'p2', 'q2', 'i2'],
            'generator': ['target_p', 'p', 'q', 'i']
        }
        self.scenario_distances = pd.DataFrame(dtype=float, columns=pd.MultiIndex.from_tuples(
            [(elt_name, arg) for elt_name, args in self.check_values.items() for arg in args]))
        self.init_elts_lists = {}
        self.distances_per_elt = {}

    def get_scen_distances(self) -> pd.DataFrame:
        return self.scenario_distances

    def plot_scen_distances(self) -> None:
        self.scenario_distances.plot()
        plt.show()

    def init_distance_frames(self, net: pp.network.Network) -> None:
        for elt_name in self.check_values:
            self.init_elts_lists[elt_name] = getattr(
                net, f'get_{elt_name}s')().loc[:, self.check_values[elt_name]].add_prefix('init_')
            self.distances_per_elt[elt_name] = pd.DataFrame(
                columns=self.check_values[elt_name], dtype=float)

    def save_iter_distances(self, net: pp.network.Network, variant: str) -> None:
        for elt_name in self.check_values:
            var_elt_list = getattr(
                net, f'get_{elt_name}s')().loc[:, self.check_values[elt_name]].add_prefix('var_')
            compare_df = pd.concat(
                [self.init_elts_lists[elt_name], var_elt_list], axis=1)
            self.distances_per_elt[elt_name].loc[variant] = {arg: minkowski_rel(
                compare_df[f'init_{arg}'], compare_df[f'var_{arg}']) for arg in self.check_values[elt_name]}

    def save_scen_distances(self, scen_id) -> None:
        for elt_name in self.check_values:
            self.scenario_distances.loc[
                scen_id, (elt_name, self.check_values[elt_name])] = self.distances_per_elt[elt_name].mean(axis=0).values

    def save_record(self, data: pd.DataFrame):
        attr_name = str(data.index.name)
        attr_data = getattr(self, attr_name)
        setattr(self, attr_name, pd.concat(
            [attr_data, data], ignore_index=True))
