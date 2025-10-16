import pandas as pd

import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimData import SimData
from SimUtils import get_real_bus_id


class ScenarioAnalyser:
    def __init__(self, sim_data: SimData, p_mw: float, q_mvar: float) -> None:
        self.net = sim_data.get_net()
        self.p = p_mw
        self.q = q_mvar
        self.results = pd.DataFrame(columns=sim_data.get_cap_results().columns)

    # def init_results(self) -> pd.DataFrame:
    #     bus_ids = [get_real_bus_id(bid, self.net)
    #                for bid in self.net.get_buses().name.index]
    #     return pd.DataFrame(columns=bus_ids, dtype=int)

    def analyse(self, scen_id: str, n_iter: int) -> None:
        lf_result = lf.run_ac(self.net)[0]
        if lf_result.status == lf.ComponentStatus.CONVERGED:
            self.calculate_capacity(scen_id, n_iter)
        else:
            self.add_empty_result(scen_id, n_iter)

# TODO - Refine lf calculations, add limits not to overcome
# TODO - Add the number of differences between the two results set for each iteration
    def calculate_capacity(self, scen_id: str = 'InitialState', n_iter: int = 0) -> None:
        tmp_res = {}
        cap_variant = f'{scen_id}_C'
        self.net.clone_variant(scen_id, cap_variant)
        self.net.set_working_variant(cap_variant)

        for bus_id, bus_data in self.net.get_buses().iterrows():
            real_bus_id = get_real_bus_id(str(bus_id), self.net)
            cap_load_id = f'LD{real_bus_id}_C'
            self.net.create_loads(
                id=cap_load_id, voltage_level_id=bus_data['voltage_level_id'], bus_id=real_bus_id, p0=self.p, q0=self.q)
            lf_result = lf.run_ac(self.net)[0]
            tmp_res[real_bus_id] = int(
                lf_result.status == lf.ComponentStatus.CONVERGED)
            self.net.remove_elements(cap_load_id)

        self.net.set_working_variant(scen_id)
        self.net.remove_variant(cap_variant)
        self.results.loc[f'{scen_id}_I{n_iter:03d}'] = tmp_res

    def add_empty_result(self, scen_id: str, n_iter: int) -> None:
        self.results.loc[f'{scen_id}_I{n_iter:03d}'] = [
            0 for _ in self.results.columns]

# TODO - Link analysis to obf_params to see how to select the best obf net in the end
    def agg_results(self, cap_results: pd.DataFrame) -> pd.DataFrame:
        scen_keys = self.results.index.map(lambda idx: idx.split('_I', 1)[0])
        agg_res_df = self.results.groupby(scen_keys).mean()
        print(cap_results)
        # Using pd.concat here might gain some time, but need to setattr agin afterwards -> modifying SimData
        cap_results = pd.concat([cap_results, agg_res_df])
        # for idx, row in agg_res_df.iterrows():
        #     cap_results.loc[str(idx)] = row
        self.results = self.results.iloc[0:0]
        return cap_results

        #distances = pd.Series(index=agg_res_df.index, name='distance')
        # for idx in agg_res_df.index:
        #     distance = minkowski_rel(
        #         agg_res_df.iloc[0], agg_res_df.loc[idx])
        #     distances.loc[idx] = distance
        # #agg_res_df['distance'] = distances
        # distances.drop('InitialState', inplace=True)
        # dist_per_topo = distances.groupby(
        #     distances.index.str[:4]).mean()
        # dist_per_noise = distances.groupby(
        #     distances.index.str[-4:]).mean()
        # save_record(pd.DataFrame(dist_per_topo), 'topology_analysis')
        # save_record(pd.DataFrame(dist_per_noise), 'noise_analysis')
        # save_record(agg_res_df, 'analysis')
        # save_record(self.results, 'full_results')


if __name__ == '__main__':
    print(dir(ScenarioAnalyser))
    print(ScenarioAnalyser.__dict__['__static_attributes__'])
