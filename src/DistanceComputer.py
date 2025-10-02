import pandas as pd

import pypowsybl as pp
import matplotlib.pyplot as plt

from utils import minkowski_rel


class DistanceComputer:
    def __init__(self) -> None:
        self.check_values = {
            'load': ['p', 'q', 'i'], 'line': ['r', 'x', 'g1', 'b1']}
        self.scenario_distances = pd.DataFrame(dtype=float, columns=pd.MultiIndex.from_tuples(
            [(elt_name, arg) for elt_name, args in self.check_values.items() for arg in args]))

    def compute_distances(self, net: pp.network.Network, elt_name: str, scenario_id):
        """
            Compute average distances for the arguments of a scenario (1 topo and 1 noise fixed)
        """
        print('Entering the distance computing:')
        init_elt_list = getattr(
            net, f'get_{elt_name}s')().loc[:, self.check_values[elt_name]].add_prefix('init_')
        distances_df = pd.DataFrame(
            columns=self.check_values[elt_name], dtype=float)
        for variant in net.get_variant_ids():
            if variant.__contains__('_I'):
                net.set_working_variant(variant)
                var_elt_list = getattr(
                    net, f'get_{elt_name}s')().loc[:, self.check_values[elt_name]].add_prefix('var_')
                compare_df = pd.concat([init_elt_list, var_elt_list], axis=1)
                print(compare_df)
                variant_dist = {}
                for value in self.check_values[elt_name]:
                    variant_dist[value] = minkowski_rel(
                        compare_df[f'init_{value}'], compare_df[f'var_{value}'])
                distances_df.loc[variant] = variant_dist
        print(distances_df)
        net.set_working_variant('InitialState')
        self.scenario_distances.loc[
            scenario_id, (elt_name, self.check_values[elt_name])] = distances_df.mean(axis=0).values
