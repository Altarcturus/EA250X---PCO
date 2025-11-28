import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from SimUtils import get_real_bus_id, minkowski
from RuntimeTracker import RuntimeTracker


class CapacityCalculator:

    p_mw: float
    q_mvar: float
    base_res: pd.Series
    max_dist: float

    def __init__(self, net: nw.Network, p_mw: float, q_mvar: float, max_dist: float, nb_tests: int) -> None:
        self.p = p_mw
        self.q = q_mvar
        self.test_buses = self._select_test_buses(net, nb_tests)
        self.base_res = self.store_base_result(net)
        self.max_dist = max_dist
        print(f"Selected buses: {self.test_buses}")

    def store_base_result(self, net: nw.Network) -> pd.Series:
        net.set_working_variant('InitialState')
        return self._calculate(net, init=True)[0]

    def _select_test_buses(self, net: nw.Network, nb_tests) -> list[str]:
        return list(np.random.choice(net.get_buses().index, nb_tests, replace=False))

    def get_test_buses(self):
        return map(lambda x: x[:-2], self.test_buses)

    def analyse(self, net: nw.Network) -> float:
        lf_result = lf.run_ac(net)[0]
        if lf_result.status == lf.ComponentStatus.CONVERGED:
            return self._calculate(net)[1]
        else:
            return 1.0

# TODO - Refine lf calculations, add limits not to overcome
# TODO - Add the number of differences between the two results set for each iteration
    def _calculate(self, net: nw.Network, init: bool = False) -> tuple[pd.Series, float]:
        """
            A simple capacity calculation, tries to add the load at each bus of the network and keeps the result of the load flow.
            Then, compares the result with the base_result (if existing) and determines the distance between the two versions of the net.
        """

        tmp_dist = 0.0
        if init:
            tmp_res = pd.Series(index=pd.Index([], dtype=str))
        else:
            tmp_res = self.base_res.copy()

        obf_variant = net.get_working_variant_id()
        net.clone_variant(obf_variant, 'CapCal')
        net.set_working_variant('CapCal')

        bus_data = net.get_buses()

        for bus_id in self.test_buses:
            real_bus_id = get_real_bus_id(bus_id, net)
            cap_load_id = f'LD{real_bus_id}_C'
            net.create_loads(
                id=cap_load_id, voltage_level_id=bus_data.loc[bus_id].voltage_level_id, bus_id=real_bus_id, p0=self.p, q0=self.q)
            lf_result = lf.run_ac(net)[0]
            tmp_res[real_bus_id] = int(
                lf_result.status == lf.ComponentStatus.CONVERGED)
            net.remove_elements(cap_load_id)

            if not init:
                tmp_dist = minkowski(self.base_res, tmp_res, p=1)
                if tmp_dist > self.max_dist:
                    tmp_dist = 1.0
                    break

        net.set_working_variant(obf_variant)
        net.remove_variant('CapCal')
        return tmp_res, tmp_dist
