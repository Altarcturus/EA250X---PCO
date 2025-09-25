import numpy as np
import warnings as wn
import pandapower as pp

from copy import deepcopy
from utils import *
from entity.DistanceComputer import DistanceComputer
from entity.NetTransformer import NetTransformer
from pandapower.auxiliary import LoadflowNotConverged


class ObfSimulator:
    def __init__(self, net: pp.pandapowerNet, simparams: list[list[dict]], iterations: int) -> None:
        self.net = net
        self.simparams = simparams
        self.nscen = len(simparams)
        self.niter = iterations
        self.resnets = np.empty(
            (self.nscen, iterations), dtype=pp.pandapowerNet)
        self.crashrates = np.zeros(self.nscen, dtype=float)

    def simulate(self) -> None:
        for s in range(self.nscen):
            print(f'Scenario {s+1}/{self.nscen}')
            crashes = 0
            for i in range(self.niter):
                # print(f'Iteration {i+1}/{self.niter}')
                transformer = NetTransformer(deepcopy(self.net))
                try:
                    new_net = transformer.transform(
                        deepcopy(self.simparams[s]))
                    self.resnets[s, i] = new_net
                except LoadflowNotConverged:
                    wn.warn(
                        f'Load Flow did not converge for scenario {s+1}: the net was not modified.')
                    self.resnets[s, i] = self.net
                    crashes += 1
            self.crashrates[s] = crashes*100/self.niter

    def plot(self, order: int = 2) -> None:
        dc = DistanceComputer(self.net, self.resnets)
        dc.plot_dist(order)
        # dc.plot_dist(dc.manhattan)
        dc.plot_crashes(self.crashrates)
