import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from cigre_lv import create_cigre_lv
from ScenarioAnalyser import ScenarioAnalyser


class ValueObfuscator:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.base_variant = net.get_working_variant_id()
        self.scen_id = f'{self.base_variant}_N000'
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale']
        )

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def set_noise_params(self):
        scale_noise = 0.01*random.random()
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'line', 'r', 0.0, scale_noise]
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'line', 'x', 0.0, scale_noise]
        self.noise_params.loc[len(self.noise_params)] = [
            self.scen_id, 'load', 'p0', 0.0, 0.0
        ]

    def obfuscate(self, n_iter, analyser):
        self.update_scen_id()
        print(self.scen_id)
        self.set_noise_params()
        self.run_iterations(n_iter, analyser)

    def run_iterations(self, n_iter, analyser):
        for i in range(n_iter):
            variant = f'{self.scen_id}_I{i+1:03d}'
            print(variant)
            self.net.clone_variant(self.base_variant, variant)
            self.net.set_working_variant(variant)
            # heart of the method
            self.duplicate()
            # Performing calculations on the whole network
            analyser.calculate_capacity(self.net, variant)
            res = lf.run_ac(self.net)[0]
            print(res.status)
            self.remove_duplicates()

            self.net.set_working_variant(self.base_variant)
            self.net.remove_variant(variant)

    def apply_ln(self, df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
        for _, row in params.iterrows():
                df[row['arg_name']] = df[row['arg_name']].apply(
                    lambda x: x + np.random.laplace(row['loc'], row['scale']))
        return df

    def duplicate(self):
        for elt_name, params in self.noise_params.groupby('elt_name'):
            elt_df: pd.DataFrame = getattr(self.net, f'get_{elt_name}s')()
            elt_df = self.prep_df_to_update(elt_name, elt_df)
            elt_df = self.apply_ln(elt_df, params)
            getattr(self.net, f'create_{elt_name}s')(elt_df)

            # Selecting fakes (could be in a loop to create several fakes selections)
            selected_fakes = elt_df.sample(frac=0.5)
            for i in selected_fakes.index:
                self.net.connect(i)
                self.net.disconnect(i[:-2])

        
    def remove_duplicates(self):
        for elt_name in self.noise_params['elt_name']:
            # Deleting fakes, reconnecting real elts
            for i in getattr(self.net, f'get_{elt_name}s')().index:
                if i[-2:] == '_N':
                    self.net.remove_elements(i)
                else:
                    self.net.connect(i)

    def prep_df_to_update(self, name, df: pd.DataFrame):
        cols_to_keep = {
            'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
            'load': ['voltage_level_id', 'bus_id', 'p0', 'q0']
        }
        df = df[cols_to_keep[name]]
        for col in df.columns[df.columns.str.startswith('bus')]:
            df[col] = df[col].apply(self.get_real_bus_id)
            df.rename(columns={col: f'connectable_{col}'})
        df.index = df.index.map(lambda i: f'{i}_N')
        return df

    def get_real_bus_id(self, bus_id: str):
        if bus_id == '':
            return ''
        else:
            bus_list = self.net.get_buses()
            vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
            buses_at_voltage = self.net.get_bus_breaker_topology(vl_id).buses
            return buses_at_voltage.index[buses_at_voltage['bus_id'] == bus_id][0]

if __name__ == '__main__':
    network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    val_obf = ValueObfuscator(network)
    analyser = ScenarioAnalyser(network)
    analyser.calculate_capacity(network, 'InitialState')
    val_obf.obfuscate(10, analyser)
    print(analyser.results)
    analyser.aggregate_results()
    print(analyser.agg_results)
