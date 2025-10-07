import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from copy import deepcopy


class CapacityCalculator:
    def __init__(self, p_mw, q_mvar) -> None:
        self.p = p_mw
        self.q = q_mvar
        self.results = pd.DataFrame(
            columns=['scenario_id', 'bus_id', 'is_installable'])

    def calculate(self, net: nw.Network, scen_id: str):
        for bus_id, row in net.get_buses().iterrows():
            calc_net = deepcopy(net)
            bus_list = calc_net.get_buses()
            voltage_level_id = str(
                bus_list.loc[str(bus_id), 'voltage_level_id'])
            buses_at_voltage = calc_net.get_bus_breaker_topology(
                voltage_level_id).buses
            selected_bus = buses_at_voltage.index[buses_at_voltage['bus_id'] == str(
                bus_id)][0]
            calc_net.create_loads(
                id='Cap Load', voltage_level_id=row['voltage_level_id'], bus_id=selected_bus, p0=self.p, q0=self.q)
            # print(f'Created a load at bus {selected_bus}')
            lf_result = lf.run_ac(calc_net)[0]
            if lf_result.status == lf.ComponentStatus.CONVERGED:
                self.results.loc[len(self.results)] = {  # type: ignore
                    'scenario_id': scen_id, 'bus_id': selected_bus, 'is_installable': True}
            else:
                self.results.loc[len(self.results)] = {  # type: ignore
                    'scenario_id': scen_id, 'bus_id': selected_bus, 'is_installable': False}
