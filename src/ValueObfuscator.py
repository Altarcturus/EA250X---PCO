import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import SimUtils

# TODO - Rework the process to avoid useless repetitions and df creations


class ValueObfuscator():
    def __init__(self, net: nw.Network, analyser: ScenarioAnalyser) -> None:
        self.net = net
        self.analyser = analyser
        self.base_variant = 'InitialState'
        self.scen_id = f'{self.base_variant}_N000'
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale']
        )
        # self.noise_params = pd.read_csv('data/params/noise.csv')
        self.selected_noisy = self.init_selected_noisy()

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def set_base_variant(self, new_base_variant) -> None:
        self.base_variant = new_base_variant
        self.scen_id = f'{new_base_variant}_N000'

    def set_noise_params(self) -> None:
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'line', 'length', 0.3*int(self.scen_id[-3:]), 0.01
        ]
        # self.noise_params.loc[len(self.noise_params)] = [
        #     self.scen_id, 'line', 'x', 0.0, scale_noise]
        # self.noise_params.loc[len(self.noise_params)] = [
        #     self.scen_id, 'load', 'p0', 0.0, 0.0
        # ]

    def save_noise_params(self) -> None:
        SimUtils.save_record(self.noise_params, 'noise')
        SimUtils.save_record(self.selected_noisy, 'noisy_elt_selection')

    def init_selected_noisy(self) -> pd.DataFrame:
        return pd.DataFrame(columns=[f'{eid}_N' for eid in self.net.get_lines().index], dtype=bool)

    def obfuscate(self, n_scen: int, n_iter: int) -> None:
        for _ in range(n_scen):
            self.update_scen_id()
            print(self.scen_id)
            self.set_noise_params()
            self.run_iterations(n_iter)
        self.selected_noisy.fillna(value=False, inplace=True)

    def run_iterations(self, n_iter: int) -> None:
        noisy_elts_ids = self.selected_noisy.sample(
            frac=0.5, axis='columns').columns.to_list()
        self.selected_noisy.loc[self.scen_id, noisy_elts_ids] = True
        elt_df = self.get_connected_elts('line')
        elt_df = self.prep_df_to_update('line', elt_df)
        scen_noise_params = self.noise_params.loc[self.noise_params['scenario_id'] == self.scen_id]

        self.net.clone_variant(self.base_variant, self.scen_id)
        self.net.set_working_variant(self.scen_id)

        for i in range(n_iter):
            variant = f'{self.scen_id}_I{i+1:03d}'
            print(variant)
            for elt_name, params in scen_noise_params.groupby('elt_name'):
                noisy_elt_df = self.apply_ln(elt_df, params)
                getattr(self.net, f'create_{elt_name}s')(noisy_elt_df)

            for nid in noisy_elts_ids:
                self.net.connect(nid)
                self.net.disconnect(nid[:-2])

            # Performing calculations on the whole network
            lf_result = lf.run_ac(self.net)[0]
            if lf_result.status == lf.ComponentStatus.CONVERGED:
                self.analyser.calculate_capacity(self.scen_id, i)
            else:
                self.analyser.add_empty_result(self.scen_id, i)

            for nid in self.net.get_lines().index:
                if nid[-2:] == '_N':
                    self.net.remove_elements(nid)
                    if nid in noisy_elts_ids:
                        self.net.connect(nid[:-2])

        self.net.set_working_variant(self.base_variant)
        self.net.remove_variant(self.scen_id)

    def apply_ln(self, df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
        # Copying the df to avoid modifying it
        noisy_df = df.copy()
        for _, row in params.iterrows():
            # Line length is specific because not stored directly
            if row['elt_name'] == 'line' and row['arg_name'] == 'length':
                noisy_df['r'] = noisy_df['r'].apply(
                    lambda x: x*(1+np.random.laplace(row['loc'], row['scale'])))
                noisy_df['x'] = noisy_df.apply(SimUtils.get_x_from_r, axis=1)
            else:
                noisy_df[row['arg_name']] = noisy_df[row['arg_name']].apply(
                    lambda x: x*(1+np.random.laplace(row['loc'], row['scale'])))
        return noisy_df

    def remove_duplicates(self) -> None:
        for elt_name in self.noise_params['elt_name']:
            # Deleting noisy, reconnecting real elts
            for i in getattr(self.net, f'get_{elt_name}s')().index:
                if i[-2:] == '_N':
                    self.net.remove_elements(i)
                    self.net.connect(i[:-2])

    def get_connected_elts(self, elt_name: str) -> pd.DataFrame:
        elt_df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')()
        if elt_name == 'line':
            return elt_df.loc[elt_df['connected1'] & elt_df['connected2']]
        else:
            return elt_df.loc[elt_df['connected']]

    def prep_df_to_update(self, name, df: pd.DataFrame) -> pd.DataFrame:
        cols_to_keep = {
            'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
            'load': ['voltage_level_id', 'bus_id', 'p0', 'q0']
        }
        df = df[cols_to_keep[name]]
        for col in df.columns[df.columns.str.startswith('bus')]:
            df[col] = df[col].apply(SimUtils.get_real_bus_id, args=(self.net,))
            df.rename(columns={col: f'connectable_{col}'}, inplace=True)
        df.index = df.index.map(lambda i: f'{i}_N')
        return df


if __name__ == '__main__':
    print(np.random.laplace(0.1, 0.01))
    # network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    # analyser = ScenarioAnalyser(network, 0.3, 0.1)
    # val_obf = ValueObfuscator(network, analyser)
    # analyser.calculate_capacity()
    # val_obf.obfuscate(3, 10)
    # val_obf.save_noise_params()
    # print(analyser.results)
    # analyser.save_results()
    # print(analyser.agg_results)
