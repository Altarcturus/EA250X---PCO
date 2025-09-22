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

    def distances(self, resname: str, distfunc: Callable) -> pd.DataFrame:
        initdf: pd.DataFrame = getattr(self.initnet, resname)
        distances = pd.DataFrame(columns=initdf.columns, dtype=float)
        for s in range(self.nscen):
            res = {k: 0.0 for k in initdf.keys()}
            for i in range(self.niter):
                resdf = getattr(self.resnets[s, i], resname)
                for kname, kdata in initdf.items():
                    try:
                        res[kname] = max(res[kname], distfunc(kdata, resdf[kname]))
                    except TypeError:
                        pass
            distances.loc[len(distances)] = res
        return distances

    def score(self, distfunc: Callable, argscorefunc: Callable, eqscorefunc: Callable) -> tuple[pd.Series, dict[str, pd.DataFrame]]:
        """
        This function calculates a score (a float) for each scenario. 
        For each equipment, once we get the result distance (via distfunc) for every scenario and every parameter, we calculate a resulting score per equipment, using argscorefunc.
        Then, we apply eqscorefunc to obtain one value over all the equipment types, giving one float per scenario.

        Parameters
        ----------
        distfunc : Callable
            the disctance function, takes two series as input an outputs an array of distances for each scenario
        argscorefunc : Callable
            the function to aggregate the score over the various parameters of an equipment, takes a row of a dataframe and outputs one scalar
        eqscorefunc : Callable
            the function to agregate the score over the various equipments, takes two scalars and outputs one

        Returns
        -------
        scores : pandas.Series 
            The Series containing the scores for the various scenarios
        distances : dict[str, pandas.DataFrame]
            A dictionary containing the distances for the various equipments
        """

        resnames = ['res_bus', 'res_line', 'res_load',
                    'res_gen', 'res_shunt', 'res_trafo']
        scores = pd.Series(np.zeros(self.nscen, dtype=float))
        distances = {}
        for resname in resnames:
            distances[resname] = self.distances(resname, distfunc)
            tmp_score = distances[resname].apply(argscorefunc, axis=1)
            scores = scores.combine(tmp_score, eqscorefunc)
        return scores, distances
