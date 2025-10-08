import pandas as pd

import pypowsybl.network as nw
import pypowsybl.loadflow as lf


class ScenarioAnalyser:
    def __init__(self, net) -> None:
        self.p = 0.3
        self.q = 0.0
        self.net = net
        self.results = pd.DataFrame(
            columns=['scenario_id', 'bus_id', 'is_installable'])
        self.agg_results = pd.DataFrame(
            columns=['scenario_id', 'bus_id', 'score'])

    def calculate_capacity(self, net: nw.Network, scen_id: str):
        for bus_id, bus_data in net.get_buses().iterrows():
            real_bus_id: str = self.get_real_bus_id(str(bus_id))
            net.clone_variant(scen_id, f'{scen_id}_C{real_bus_id}')
            net.create_loads(
                id=f'LD{real_bus_id}_C', voltage_level_id=bus_data['voltage_level_id'], connectable_bus_id=real_bus_id, p0=self.p, q0=self.q)
            net.set_working_variant(f'{scen_id}_C{real_bus_id}')
            net.connect(f'LD{real_bus_id}_C')
            lf_result = lf.run_ac(net)[0]
            if lf_result.status == lf.ComponentStatus.CONVERGED:
                self.results.loc[len(self.results)] = [scen_id, real_bus_id, 1]
            else:
                self.results.loc[len(self.results)] = [scen_id, real_bus_id, 0]
            net.remove_elements(f'LD{real_bus_id}_C')
            net.set_working_variant(scen_id)
            net.remove_variant(f'{scen_id}_C{real_bus_id}')

    def aggregate_results(self):
        self.agg_results = self.results[self.results['scenario_id']
                                        == 'InitialState']
        for bus_id in self.net.get_buses().index:
            real_bus_id: str = self.get_real_bus_id(str(bus_id))
            filtered = self.results.loc[(self.results['bus_id'] == real_bus_id) & (
                self.results['scenario_id'] != 'InitialState')]
            install_rate = filtered['is_installable'].sum()/len(filtered)
            self.agg_results.loc[len(self.agg_results)] = [
                filtered.iloc[0]['scenario_id'][:-5], real_bus_id, install_rate]

    def get_real_bus_id(self, bus_id: str) -> str:
        if bus_id == '':
            return ''
        else:
            bus_list = self.net.get_buses()
            vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
            buses_at_voltage = self.net.get_bus_breaker_topology(vl_id).buses
            return buses_at_voltage.index[buses_at_voltage['bus_id'] == bus_id][0]
