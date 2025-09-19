import numpy as np
import pandapower as pp
import matplotlib.pyplot as plt

from entity.DistanceComputer import DistanceComputer


class ResDisplay:
    def __init__(self) -> None:
        self.tables = ['bus', 'line', 'load', 'gen', 'shunt', 'trafo']
        self.fig, self.ax = plt.subplots(2, 3)

    def plot_euclid(self, initnet: pp.pandapowerNet, resnets: np.ndarray) -> None:
        dcomputer = DistanceComputer(initnet, resnets)
        for eq in range(len(self.tables)):
            values = dcomputer.distances(
                'res_'+self.tables[eq], dcomputer.euclid)
            subplt = self.ax[eq // 3, eq % 3]
            subplt.plot(values)
            subplt.legend(values.keys())
            subplt.set_title(self.tables[eq])
        plt.show()

    def plot_crashes(self, rates):
        plt.plot(rates)
        plt.show()
