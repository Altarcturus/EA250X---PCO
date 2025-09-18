import numpy as np
import pandas as pd
import pandapower as pp

from typing import Callable

class DistanceComputer:
    def __init__(self, initnet: pp.pandapowerNet, resnets: np.ndarray) -> None:
        self.initnet = initnet
        self.resnets = resnets
        self.nscen = len(self.resnets)
        self.niter = len(self.resnets[0])

    def euclid(self, vec1: pd.Series, vec2: pd.Series) -> float:
        return np.sqrt(sum((x-y)**2 for x, y in zip(vec1, vec2)))

    def compute_dist(self, func: Callable, df1: pd.DataFrame, df2: pd.DataFrame) -> np.ndarray:
        nkeys = len(df1.keys())
        res = np.zeros(nkeys, dtype=float)
        for k in range(nkeys):
            try:
                res[k] = func(df1[df1.keys()[k]], df2[df2.keys()[k]])
            except TypeError:
                pass
        return res

    def distances(self, resname: str, distfunc: Callable) -> pd.DataFrame:
        initdf = getattr(self.initnet, resname)
        nkeys = len(initdf.keys())
        distances = np.zeros((self.nscen, nkeys), dtype=float)
        for s in range(self.nscen):
            edist = np.zeros(nkeys)
            for i in range(self.niter):
                edist += self.compute_dist(distfunc, initdf,
                                           getattr(self.resnets[s, i], resname))
            distances[s] = edist/self.niter
        return pd.DataFrame(distances, columns=initdf.keys())