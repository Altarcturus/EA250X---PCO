import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimUtils import get_real_bus_id, minkowski_rel


class CapacityCalculator:

    p_mw: float
    q_mvar: float
    base_res: pd.Series

    def __init__(self, p_mw, q_mvar) -> None:
        self.p = p_mw
        self.q = q_mvar

    def store_base_result(self, net: nw.Network):
        net.set_working_variant('InitialState')
        self.base_res = self._calculate_capacity(net)

    def analyse(self, net: nw.Network) -> float:
        lf_result = lf.run_ac(net)[0]
        if lf_result.status == lf.ComponentStatus.CONVERGED:
            return minkowski_rel(self.base_res, self._calculate_capacity(net))
        else:
            return minkowski_rel(self.base_res, self._empty_res(net))

# TODO - Refine lf calculations, add limits not to overcome
# TODO - Add the number of differences between the two results set for each iteration
    def _calculate_capacity(self, net: nw.Network) -> pd.Series:
        tmp_res = {}
        obf_variant = net.get_working_variant_id()
        net.clone_variant(obf_variant, 'CapCal')
        net.set_working_variant('CapCal')

        for bus_id, bus_data in net.get_buses().iterrows():
            real_bus_id = get_real_bus_id(str(bus_id), net)
            cap_load_id = f'LD{real_bus_id}_C'
            net.create_loads(
                id=cap_load_id, voltage_level_id=bus_data.voltage_level_id, bus_id=real_bus_id, p0=self.p, q0=self.q)
            lf_result = lf.run_ac(net)[0]
            tmp_res[real_bus_id] = int(
                lf_result.status == lf.ComponentStatus.CONVERGED)
            net.remove_elements(cap_load_id)

        net.set_working_variant(obf_variant)
        net.remove_variant('CapCal')
        return pd.Series(tmp_res)

    def _empty_res(self, net) -> pd.Series:
        tmp_res = {}
        for bus_id in net.get_buses().index:
            tmp_res[get_real_bus_id(bus_id, net)] = 0
        return pd.Series(tmp_res)
