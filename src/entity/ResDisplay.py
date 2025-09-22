import numpy as np
import pandapower as pp
import matplotlib.pyplot as plt

from entity.DistanceComputer import DistanceComputer


class ResDisplay:
    def __init__(self) -> None:
        self.fig, self.ax = plt.subplots(2, 3)

    def plot_euclid(self, initnet: pp.pandapowerNet, resnets: np.ndarray) -> None:
        dcomputer = DistanceComputer(initnet, resnets)
        scores, distances = dcomputer.score(dcomputer.euclid, np.max, max)
        pos = 0
        for eq in distances:
            values = distances[eq]
            subplt = self.ax[pos // 3, pos % 3]
            subplt.plot(values)
            subplt.legend(values.keys())
            subplt.set_title(eq)
            pos += 1
        plt.show()
        plt.plot(scores)
        plt.show()

    def plot_crashes(self, rates):
        plt.plot(rates)
        plt.show()