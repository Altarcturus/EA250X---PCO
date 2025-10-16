import os
import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimData import SimData
from SimUtils import apply_ln, load_network, minkowski_rel

# TODO - Create a class to manage the simulation entirely : Obfuscation + Best result selection

class ResultsAnalyser:
    def __init__(self, sim_data: SimData) -> None:
        self.net = sim_data.get_net()
        self.sim_data = sim_data
        # self.analysis = pd.read_csv(
        #     f'{obf_results}/analysis.csv', index_col='id').drop('InitialState')
        # self.noise_values = pd.read_csv(
        #     f'{obf_results}/noise.csv', index_col='id')
        # self.noise_params = pd.read_csv(
        #     f'{obf_results}/noisy_elt_selection.csv', index_col='id')
        # self.topo_params = pd.read_csv(
        #     f'{obf_results}/fake_elt_selection.csv', index_col='id')
        self.distances = self.calculate_distances()
        self.noise_values = sim_data.get_tweaks()
        self.noise_params = sim_data.get_noise_choices()
        self.topo_params = sim_data.get_topo_choices()
        
    def calculate_distances(self) -> pd.DataFrame:
        agg_res_df = self.sim_data.get_cap_results()
        distances = pd.DataFrame(index=agg_res_df.index, columns=['distance'])
        for idx in agg_res_df.index:
            distance = minkowski_rel(
                agg_res_df.iloc[0], agg_res_df.loc[idx])
            distances.loc[idx] = distance
        return distances

    def find_best_result(self) -> tuple[str, float]:
        best_id = ''
        tot_score = 0
        max_loc = self.noise_values['loc'].max()
        max_scale = self.noise_values['scale'].max()
        best_scen_ids = self.distances.nsmallest(5, 'Distance').index

        for scen_id in best_scen_ids:
            selected_values = self.noise_values.loc[self.noise_values['scenario_id'] == scen_id]
            loc_score = selected_values['loc'].sum()/(
                len(selected_values)*max_loc)
            scale_score = selected_values['scale'].sum()/(
                len(selected_values)*max_scale)
            noise_score = (loc_score + scale_score)/2
            topo_score = self.topo_params.loc[scen_id[:4]].sum()/(
                len(self.topo_params.columns))
            new_tot_score = (topo_score + noise_score)/2
            if new_tot_score > tot_score:
                tot_score = new_tot_score
                best_id = scen_id
        return best_id, tot_score

    def update_net_from_params(self, scen_id):
        selected_values = self.noise_values.loc[self.noise_values['scenario_id'] == scen_id]
        selected_noisy = [
            nid[:-2] for nid in self.noise_params.loc[scen_id, self.noise_params.loc[scen_id]].index]
        selected_fakes = self.topo_params.loc[
            scen_id[:4], self.topo_params.loc[scen_id[:4]]].index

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
            update_df = apply_ln(elt_df, params)
            updater(update_df)

        return self.net


if __name__ == '__main__':
    # net = load_network('data/CIGRE_LV.zip', 'CIGRE')
    # obf_picker = ResultsAnalyser(net, 'data/save')
    # scen_id, score = obf_picker.find_best_result()
    # obf_net = obf_picker.update_net_from_params(scen_id)
    # lf_result = lf.run_ac(obf_net)[0]
    # print(lf_result.status)
    # print(scen_id)
    # obf_net.save('data/obf_net/network.xml', format='CGMES')
    pass