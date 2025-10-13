import pandas as pd

import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimUtils import SimUtils

class ScenarioAnalyser:
    def __init__(self, net: nw.Network, p_mw: float, q_mvar: float) -> None:
        self.net = net
        self.p = p_mw
        self.q = q_mvar
        self.results = self.init_results()

    def init_results(self) -> pd.DataFrame:
        bus_ids = [SimUtils.get_real_bus_id(bid, self.net)
                   for bid in self.net.get_buses()['name'].index]
        return pd.DataFrame(columns=bus_ids, dtype=int)

    def calculate_capacity(self, scen_id: str = 'InitialState') -> None:
        tmp_res = {}
        for bus_id, bus_data in self.net.get_buses().iterrows():
            real_bus_id = SimUtils.get_real_bus_id(str(bus_id), self.net)

            cap_variant = f'{scen_id}_C{real_bus_id}'
            self.net.clone_variant(scen_id, cap_variant)
            self.net.set_working_variant(cap_variant)

            cap_load_id = f'LD{real_bus_id}_C'
            self.net.create_loads(
                id=cap_load_id, voltage_level_id=bus_data['voltage_level_id'], connectable_bus_id=real_bus_id, p0=self.p, q0=self.q)
            self.net.connect(cap_load_id)

            lf_result = lf.run_ac(self.net)[0]
            tmp_res[real_bus_id] = int(
                lf_result.status == lf.ComponentStatus.CONVERGED)
            
            self.net.remove_elements(cap_load_id)
            self.net.set_working_variant(scen_id)
            self.net.remove_variant(cap_variant)

        self.results.loc[scen_id] = tmp_res

    def add_empty_result(self, scen_id):
        self.results.loc[scen_id] = [0 for _ in self.results.columns]

    def aggregate_results(self):
        group_keys = self.results.index.map(lambda idx: idx.split('_I', 1)[0])
        agg_res_df = self.results.groupby(group_keys).mean()
        distances = pd.Series(index=agg_res_df.index, name='Distance')
        for idx in agg_res_df.index:
            distance = SimUtils.minkowski_rel(agg_res_df.iloc[0], agg_res_df.loc[idx])
            distances[idx] = distance
        agg_res_df['Distance'] = distances
        SimUtils.save_record(agg_res_df, 'analysis')

if __name__ == '__main__':
    print(dir(ScenarioAnalyser))
    print(ScenarioAnalyser.__dict__['__static_attributes__'])