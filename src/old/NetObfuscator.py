import random
import numpy as np
import pandas as pd

from RuntimeTracker import RuntimeTracker
from copy import deepcopy
from SimData import SimData
from ScenarioAnalyser import ScenarioAnalyser
from SimUtils import apply_ln, connect_elts, fill_false, get_real_bus_id


COLS_TO_KEEP = {
    'line': ['voltage_level1_id', 'bus1_id', 'voltage_level2_id', 'bus2_id', 'r', 'x', 'b1', 'g1', 'b2', 'g2'],
    'load': ['voltage_level_id', 'bus_id', 'p0', 'q0'],
    'generator': ['voltage_level_id', 'bus_id', 'max_p', 'min_p', 'target_p', 'target_q', 'target_v', 'rated_s', 'voltage_regulator_on']
}


class NetObfuscator():
    def __init__(self, sim_data: SimData) -> None:
        self.net = sim_data.get_net()
        self.top_id = 0
        self.val_id = 0
        self.sim_data = sim_data
        self.noise_args = pd.read_csv(
            'data/params/noise_args.csv', index_col='id')

    def get_scen_id(self) -> str:
        if self.val_id != 0:
            return f'T{self.top_id:03d}_N{self.val_id:03d}'
        else:
            return f'T{self.top_id:03d}'

    def obfuscate(self, analyser: ScenarioAnalyser, n_topo: int, n_noise: int, n_iter: int) -> None:
        for t in range(n_topo):
            self.top_id = t+1
            self.net.clone_variant('InitialState', 'TopObf')
            self.net.set_working_variant('TopObf')
            connect_elts(self.net, self.select_ids('topo_choices', 0.5))

            for n in range(n_noise):
                self.val_id = n+1
                self.run_iterations(analyser, n_iter)

            self.sim_data.update_data('noise_choices', fill_false)
            self.net.set_working_variant('InitialState')
            self.net.remove_variant('TopObf')
            self.val_id = 0

        self.sim_data.update_data('topo_choices', fill_false)
        self.top_id = 0

    def select_ids(self, df_name: str, prop: float) -> list[str]:
        choices: pd.DataFrame = getattr(self.sim_data, df_name)
        selected_elts_ids = choices.sample(
            frac=prop, axis=1).columns.to_list()
        choices.loc[self.get_scen_id(), selected_elts_ids] = True
        setattr(self.sim_data, df_name, choices)
        return selected_elts_ids

    def set_noise_params(self, pct: float) -> pd.DataFrame:
        tweaks = self.sim_data.get_tweaks()
        noise_mag = pct*self.val_id/100
        for idx, args in self.noise_args.iterrows():
            tweaks.loc[f'{self.get_scen_id()}_{idx}'] = [
                args.elt_name, args.arg_name, noise_mag, noise_mag/100
            ]
        self.sim_data.set_tweaks(tweaks)
        return tweaks.filter(like=self.get_scen_id(), axis=0)

    def run_iterations(self, analyser: ScenarioAnalyser, n_iter: int) -> None:
        noisy_idx = []
        update_dict = {}
        noise_params = self.set_noise_params(10)
        selected_idx = self.select_ids('noise_choices', 0.5)

        for elt_name in noise_params.elt_name.unique():
            update_df = self.get_update_df(elt_name, selected_idx)
            update_dict[elt_name] = update_df
            noisy_idx += update_df.index.to_list()

        self.net.clone_variant('TopObf', 'ValObf')
        self.net.set_working_variant('ValObf')

        for i in range(n_iter):
            for elt_name, params in noise_params.groupby('elt_name'):
                noisy_elt_df = apply_ln(update_dict[elt_name], params)
                getattr(self.net, f'create_{elt_name}s')(noisy_elt_df)

            for nid in noisy_idx:
                self.net.connect(nid)
                self.net.disconnect(nid[:-2])

            analyser.analyse(f'{self.get_scen_id()}_I{i+1:03d}', 'ValObf')

            for nid in noisy_idx:
                self.net.remove_elements(nid)
                self.net.connect(nid[:-2])

        self.sim_data.update_data('cap_results', analyser.agg_results)
        self.net.set_working_variant('TopObf')
        self.net.remove_variant('ValObf')

    def get_update_df(self, elt_name: str, sel_idx: list[str]) -> pd.DataFrame:
        df: pd.DataFrame = deepcopy(getattr(self.net, f'get_{elt_name}s')())
        connected_cols = df.columns[df.columns.str.startswith('connected')]
        df = df.loc[df[connected_cols].all(axis=1)].filter(sel_idx, axis=0)
        df = df[COLS_TO_KEEP[elt_name]]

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
