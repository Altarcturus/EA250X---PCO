import time
import pandas as pd

import pypowsybl.loadflow as lf

from SimData import SimData
from SimUtils import get_real_bus_id
from RuntimeTracker import RuntimeTracker


class ScenarioAnalyser:
    def __init__(self, sim_data: SimData, p_mw: float, q_mvar: float) -> None:
        self.net = sim_data.get_net()
        self.p = p_mw
        self.q = q_mvar
        self.results = pd.DataFrame(columns=sim_data.get_cap_results().columns)

    def analyse(self, scen_id: str = 'InitialState', base_var: str ='InitialState') -> None:
        lf_result = lf.run_ac(self.net)[0]
        if lf_result.status == lf.ComponentStatus.CONVERGED:
            self.calculate_capacity(scen_id, base_var)
        else:
            self.add_empty_result(scen_id)

# TODO - Refine lf calculations, add limits not to overcome
# TODO - Add the number of differences between the two results set for each iteration
    def calculate_capacity(self, scen_id: str, base_var: str) -> None:
        tmp_res = {}
        self.net.clone_variant(base_var, 'CapCal')
        self.net.set_working_variant('CapCal')

        for bus_id, bus_data in self.net.get_buses().iterrows():
            real_bus_id = get_real_bus_id(str(bus_id), self.net)
            if real_bus_id in self.results.columns:
                cap_load_id = f'LD{real_bus_id}_C'
                self.net.create_loads(
                    id=cap_load_id, voltage_level_id=bus_data.voltage_level_id, bus_id=real_bus_id, p0=self.p, q0=self.q)
                lf_result = lf.run_ac(self.net)[0]
                tmp_res[real_bus_id] = int(
                    lf_result.status == lf.ComponentStatus.CONVERGED)
                self.net.remove_elements(cap_load_id)

        self.net.set_working_variant(base_var)
        self.net.remove_variant('CapCal')
        self.results.loc[scen_id] = tmp_res

    def add_empty_result(self, scen_id: str) -> None:
        self.results.loc[scen_id] = [
            0 for _ in self.results.columns]

# TODO - Link analysis to obf_params to see how to select the best obf net in the end
    def agg_results(self, cap_results: pd.DataFrame) -> pd.DataFrame:
        scen_keys = self.results.index.map(lambda idx: idx.split('_I', 1)[0])
        agg_res_df = self.results.groupby(scen_keys).mean()
        cap_results = pd.concat([cap_results, agg_res_df])
        self.results = self.results.iloc[0:0]
        return cap_results


if __name__ == '__main__':
    print(dir(ScenarioAnalyser))
    print(ScenarioAnalyser.__dict__['__static_attributes__'])
