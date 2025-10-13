import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from cigre_lv import create_cigre_lv
from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import SimUtils


class ValueObfuscator():
    def __init__(self, net: nw.Network, analyser: ScenarioAnalyser) -> None:
        self.net = net
        self.analyser = analyser
        self.base_variant = 'InitialState'
        self.scen_id = f'{self.base_variant}_N000'
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale']
        )
        self.selected_noisy = pd.DataFrame(dtype=bool)
    
    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'
    
    def set_base_variant(self, new_base_variant):
        self.base_variant = new_base_variant
        self.scen_id = f'{new_base_variant}_N000'
        
    def set_noise_params(self):
        scale_noise = int(self.scen_id[-3:])*random.random()/500
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'line', 'r', 0.0, scale_noise]
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'line', 'x', 0.0, scale_noise]
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'load', 'p0', 0.0, 0.0
        ]
    
    def save_noise_params(self):
        SimUtils.save_record(self.noise_params, 'noise')
        SimUtils.save_record(self.selected_noisy, 'noisy_elt_selection')

    def obfuscate(self, n_scen, n_iter):
        for _ in range(n_scen):
            self.update_scen_id()
            print(self.scen_id)
            self.set_noise_params()
            self.run_iterations(n_iter)

    def run_iterations(self, n_iter):
        for elt_name, params in self.noise_params.groupby('elt_name'):
            elt_df = self.get_connected_elts(elt_name)
            self.selected_noisy[elt_df.index] = pd.DataFrame(columns=elt_df.index)
        for i in range(n_iter):
            variant = f'{self.scen_id}_I{i+1:03d}'
            print(variant)
            self.net.clone_variant(self.base_variant, variant)
            self.net.set_working_variant(variant)
            # heart of the method
            self.duplicate(variant)
            # Performing calculations on the whole network
            lf_result = lf.run_ac(self.net)[0]
            if lf_result.status == lf.ComponentStatus.CONVERGED:
                self.analyser.calculate_capacity(variant)
            else:
                self.analyser.add_empty_result(variant)
            # res = lf.run_ac(self.net)[0]
            # print(res.status)
            self.remove_duplicates()

            self.net.set_working_variant(self.base_variant)
            self.net.remove_variant(variant)

    def init_selected_noisy(self):
        pass

    def apply_ln(self, df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
        for _, row in params.iterrows():
                df[row['arg_name']] = df[row['arg_name']].apply(
                    lambda x: x + np.random.laplace(row['loc'], row['scale']))
        return df

    def duplicate(self, variant):
        for elt_name, params in self.noise_params.groupby('elt_name'):
            # elt_df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')()
            elt_df = self.get_connected_elts(elt_name)
            elt_df = self.prep_df_to_update(elt_name, elt_df)
            elt_df = self.apply_ln(elt_df, params)
            getattr(self.net, f'create_{elt_name}s')(elt_df)
            #self.selected_noisy[elt_df.index] = pd.DataFrame(columns=elt_df.index)

            # Selecting which noisy elts to keep (could be in a loop to create several fakes selections)
            selected_noisy = elt_df.sample(frac=0.5)
            for i in selected_noisy.index:
                self.net.connect(i)
                self.net.disconnect(i[:-2])
                self.selected_noisy.loc[variant, i] = True
        #self.selected_noisy.fillna(value=False, inplace=True)

        
    def remove_duplicates(self):
        for elt_name in self.noise_params['elt_name']:
            # Deleting fakes, reconnecting real elts
            for i in getattr(self.net, f'get_{elt_name}s')().index:
                if i[-2:] == '_N':
                    self.net.remove_elements(i)
                else:
                    self.net.connect(i)
    
    def get_connected_elts(self, elt_name) -> pd.DataFrame:
        elt_df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')()
        if elt_name == 'line':
            return elt_df.loc[elt_df['connected1'] & elt_df['connected2']]
        else:
            return elt_df.loc[elt_df['connected']]

    def prep_df_to_update(self, name, df: pd.DataFrame):
        cols_to_keep = {
            'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
            'load': ['voltage_level_id', 'bus_id', 'p0', 'q0']
        }
        df = df[cols_to_keep[name]]
        for col in df.columns[df.columns.str.startswith('bus')]:
            df[col] = df[col].apply(SimUtils.get_real_bus_id, args=(self.net,))
            df.rename(columns={col: f'connectable_{col}'})
        df.index = df.index.map(lambda i: f'{i}_N')
        return df

if __name__ == '__main__':
    network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    analyser = ScenarioAnalyser(network, 0.3, 0.1)
    val_obf = ValueObfuscator(network, analyser)
    analyser.calculate_capacity('InitialState')
    val_obf.obfuscate(3, 10)
    val_obf.save_noise_params()
    print(analyser.results)
    analyser.aggregate_results()
    # print(analyser.agg_results)
