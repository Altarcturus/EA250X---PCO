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
            # Here we take the average distance, but it could be something else (the max for example)
            for i in range(self.niter):
                edist += self.compute_dist(distfunc, initdf,
                                           getattr(self.resnets[s, i], resname))
            distances[s] = edist/self.niter
        return pd.DataFrame(distances, columns=initdf.keys())

    def score(self, distfunc: Callable, argscorefunc: Callable, eqscorefunc: Callable) -> pd.Series:
        """
        This function calculates a score (a float) for each scenario. 
        For each equipment, once we get the result distance (via distfunc) for every scenario and every parameter, we calculate a resulting score per equipment, using argscorefunc.
        Then, we apply eqscorefunc to obtain one value over all the equipment types, giving one float per scenario.
        """

        resnames = ['res_bus', 'res_line', 'res_load',
                    'res_gen', 'res_shunt', 'res_trafo']
        scores = pd.Series(np.zeros(self.nscen, dtype=float))
        for resname in resnames:
            distances = self.distances(resname, distfunc)
            tmp_score = distances.apply(argscorefunc, axis=1)
            scores = scores.combine(tmp_score, eqscorefunc)
        return scores
