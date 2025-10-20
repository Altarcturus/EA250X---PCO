import random
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from copy import deepcopy
from SimData import SimData
from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import apply_ln, fill_false, get_real_bus_id, save_record

MAX_NB_NOISE = 1000
# TODO - Rework the process to avoid useless repetitions and df creations


class ValueObfuscator():
    def __init__(self, sim_data: SimData) -> None:
        self.net = sim_data.get_net()
        self.base_variant = 'InitialState'
        self.scen_id = 0
        self.sim_data = sim_data
        self.created_elts = self.sim_data.get_modified_ids()

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        # self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def set_base_variant(self, new_base_variant: str) -> None:
        self.base_variant = new_base_variant
        # self.scen_id = f'{new_base_variant}_N000'

    def save_noise_params(self) -> None:
        # save_record(self.noise_params, 'noise')
        # save_record(self.selected_noisy, 'noisy_elt_selection')
        pass

    def obfuscate(self, analyser: ScenarioAnalyser, n_topo: int, n_noise: int, n_iter: int) -> None:
        for t in range(n_topo):
            self.update_scen_id()
            self.scen_id = (t+1)*(MAX_NB_NOISE**2)
            self.net.clone_variant('InitialState', 'TopObf')
            self.net.set_working_variant('TopObf')

            self.sim_data.update_data('topo_choices', self.connect_fakes)
            for n in range(n_noise):
                self.scen_id
                self.update_scen_id()
                print(self.scen_id)
                self.sim_data.update_data('tweaks', self.set_noise_params, 10)
                self.sim_data.update_data(
                    'noise_choices', self.select_noisy_ids)
                self.run_iterations(analyser, n_iter)
            self.sim_data.update_data('noise_choices', fill_false)

            self.net.set_working_variant('InitialState')
            self.net.remove_variant('TopObf')
        self.sim_data.update_data('topo_choices', fill_false)

    def connect_fakes(self, topo_choices) -> pd.DataFrame:
        for elt_id in random.sample(self.created_elts, int(0.5*len(self.created_elts))):
            self.net.connect(elt_id)
            topo_choices.loc[self.scen_id//(MAX_NB_NOISE**2), elt_id] = True
        return topo_choices

    def set_noise_params(self, tweaks: pd.DataFrame, pct: float) -> pd.DataFrame:
        noise_mag = pct*((self.scen_id//MAX_NB_NOISE) % MAX_NB_NOISE)/100
        tweaks.loc[len(tweaks)] = [
            self.scen_id//MAX_NB_NOISE, 'line', 'length', noise_mag, noise_mag/100
        ]
        # self.noise_params.loc[len(self.noise_params)] = [
        #     self.scen_id, 'line', 'x', 0.0, scale_noise]
        # self.noise_params.loc[len(self.noise_params)] = [
        #     self.scen_id, 'load', 'p0', 0.0, 0.0
        # ]
        return tweaks

    def select_noisy_ids(self, noise_choices: pd.DataFrame) -> pd.DataFrame:
        noisy_elts_ids = noise_choices.sample(
            frac=0.5, axis='columns').columns.to_list()
        noise_choices.loc[self.scen_id//MAX_NB_NOISE, noisy_elts_ids] = True
        return noise_choices

    def run_iterations(self, analyser: ScenarioAnalyser, n_iter: int) -> None:
        elt_df = self.get_update_df('line')
        scen_noise_params = self.sim_data.get_tweaks().loc[self.sim_data.get_tweaks()[
            'scenario_id'] == self.scen_id//MAX_NB_NOISE]

        self.net.clone_variant('TopObf', 'ValObf')
        self.net.set_working_variant('ValObf')

        for i in range(n_iter):
            variant = f'{self.scen_id}_I{i+1:03d}'
            variant =
            print(variant)
            for elt_name, params in scen_noise_params.groupby('elt_name'):
                noisy_elt_df = apply_ln(elt_df, params)
                getattr(self.net, f'create_{elt_name}s')(noisy_elt_df)

            for nid in elt_df.index:
                self.net.connect(nid)
                self.net.disconnect(nid[:-2])

            # Performing calculations on the whole network
            analyser.analyse(self.scen_id, i)

            for nid in elt_df.index:
                self.net.remove_elements(nid)
                self.net.connect(nid[:-2])

        self.sim_data.update_data('cap_results', analyser.agg_results)
        self.net.set_working_variant('TopObf')
        self.net.remove_variant('ValObf')

    def get_update_df(self, elt_name: str) -> pd.DataFrame:
        cols_to_keep = {
            'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
            'load': ['voltage_level_id', 'bus_id', 'p0', 'q0']
        }
        df: pd.DataFrame = deepcopy(getattr(self.net, f'get_{elt_name}s')())
        df = df.loc[df.loc[:, df.columns.str.startswith(
            'connected')].all(axis=1)]
        # The fraction of noisy elements has to be chosen from outside
        df = df.sample(frac=0.5)
        df = df[cols_to_keep[elt_name]]
        for col in df.columns[df.columns.str.startswith('bus')]:
            df[col] = df[col].apply(get_real_bus_id, args=(self.net,))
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
