import os
import time
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimUtils import SimUtils
from ScenarioAnalyser import ScenarioAnalyser
from TopologyObfuscator import TopologyObfuscator

# TODO - Create a class to manage the simulation entirely : Obfuscation + Best result selection


class ObfSimulator:
    def __init__(self, filepath: str) -> None:
        self.net = self.load_network(filepath)

    def load_network(self, filepath: str) -> nw.Network:
        match filepath.split('.')[-1]:
            case 'xlsx':
                return SimUtils.create_cigre_lv(filepath)
            case 'zip':
                return SimUtils.create_cigre_lv(filepath)
            case _:
                return nw.create_empty()

    def save_obf_results(self, top_obf: TopologyObfuscator, analyser: ScenarioAnalyser) -> None:
        top_obf.save_obf_params()
        analyser.save_results()

    def print_runtimes(self, runtimes: dict[str, float]) -> None:
        res = 'Runtimes: \n'
        for k, v in runtimes.items():
            res += f' - {k}: {v} s\n'
        print(res)

    def run_obfuscation(self, cap_p: float, cap_q: float, n_topo: int, n_noise: int, n_iter: int) -> None:
        runtimes = {}
        start = time.time()
        analyser = ScenarioAnalyser(self.net, cap_p, cap_q)
        top_obf = TopologyObfuscator(self.net, analyser)
        analyser.calculate_capacity()
        top_obf.obfuscate(n_topo, n_noise, n_iter)
        obf_time = time.time()
        runtimes['Obfuscation'] = obf_time - start
        self.save_obf_results(top_obf, analyser)
        save_time = time.time()
        runtimes['Saving results'] = save_time - obf_time
        self.print_runtimes(runtimes)

    def find_best_result(self, obf_results) -> tuple[str, float]:
        best_id = ''
        tot_score = 0
        analysis = pd.read_csv(
            f'{obf_results}/analysis.csv', index_col='id').drop('InitialState')

        noise_values = pd.read_csv(f'{obf_results}/noise.csv', index_col='id')
        max_loc = noise_values['loc'].max()
        max_scale = noise_values['scale'].max()

        topo_params = pd.read_csv(
            f'{obf_results}/fake_elt_selection.csv', index_col='id')

        best_scen_ids = analysis.nsmallest(5, 'Distance').index
        for scen_id in best_scen_ids:
            selected_values = noise_values.loc[noise_values['scenario_id'] == scen_id]
            loc_score = selected_values['loc'].sum()/(
                len(selected_values)*max_loc)
            scale_score = selected_values['scale'].sum()/(
                len(selected_values)*max_scale)
            noise_score = (loc_score + scale_score)/2
            topo_score = topo_params.loc[scen_id[:4]].sum()/(
                len(topo_params.columns))
            new_tot_score = (topo_score + noise_score)/2
            if new_tot_score > tot_score:
                tot_score = new_tot_score
                best_id = scen_id
        return best_id, tot_score

    def build_net_from_params(self, scen_id, obf_results):
        noise_values = pd.read_csv(f'{obf_results}/noise.csv', index_col='id')
        selected_values = noise_values.loc[noise_values['scenario_id'] == scen_id]

        noise_params = pd.read_csv(
            f'{obf_results}/noisy_elt_selection.csv', index_col='id')
        selected_noisy = noise_params.loc[scen_id,
                                          noise_params.loc[scen_id]].index
        selected_noisy = [nid[:-2] for nid in selected_noisy]

        topo_params = pd.read_csv(
            f'{obf_results}/fake_elt_selection.csv', index_col='id')
        selected_fakes = topo_params.loc[scen_id[:4],
                                         topo_params.loc[scen_id[:4]]].index

        for fname in os.listdir('data/params'):
            if fname.endswith('creation.csv'):
                elt_name = fname.split('_')[0]
                creator = getattr(self.net, f'create_{elt_name}s')
                data = pd.read_csv(
                    f'data/params/{elt_name}_creation.csv', index_col='id')
                data = data.loc[data.index.isin(selected_fakes)]
                data.rename(
                    columns={
                        col: col.split('_', 1)[1] for col in data.columns[data.columns.str.startswith('connectable')]},
                    inplace=True)
                creator(data)

        for elt_name, params in selected_values.groupby('elt_name'):
            cols_to_keep = ['r', 'x']  # To update!
            elt_df = getattr(self.net, f'get_{elt_name}s')()
            elt_df = elt_df.loc[elt_df.index.isin(
                selected_noisy), cols_to_keep]
            updater = getattr(self.net, f'update_{elt_name}s')
            update_df = SimUtils.apply_ln(elt_df, params)
            updater(update_df)

        return self.net


if __name__ == '__main__':
    obf_controller = ObfSimulator('data/CIGRE_LV.zip')
    # print(obf_controller.net.get_lines())
    # obf_controller.run_obfuscation(0.3, 0.1, 10, 10, 50)
    scen_id, score = obf_controller.find_best_result('data/save')
    obf_net = obf_controller.build_net_from_params(scen_id, 'data/save')
    lf_result = lf.run_ac(obf_net)[0]
    print(obf_net.get_lines())
    print(lf_result.status)
    print(scen_id)
    obf_net.save('data/network.xml', format='CGMES')
