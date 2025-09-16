import os
import numpy as np
import pandas as pd
import pandapower as pp
import matplotlib.pyplot as plt

from copy import deepcopy
from utils import euclid_compare
from pandapower.auxiliary import LoadflowNotConverged


class TweakFct:
    """
    This class represents the function used to modify the values in the various equipments of the network.

    Attributes
    ----------
    name : str
        the name of the function
    twargs : dict[str, Any]
        the various parameters that the function would take]
    """

    def __init__(self, name: str, twargs: dict) -> None:
        self.name = name
        self.twparams = twargs

    def __str__(self):
        return self.name + ', ' + str(self.twparams)

    def add(self, x: float, value: float) -> float:
        return x + value

    def pct(self, x: float, rate: float) -> float:
        return x * (1 + rate/100)

    def noise(self, x: float, dname: str, **params) -> float:
        try:
            distribution = getattr(np.random, dname)
            return x + distribution(**params)
        except AttributeError:
            print(
                f'This noise distribution does not exist : {dname}. The result will not be modified.')
            return x

    # def pct_noise(self, x, dname, **params):
    #     distribution = getattr(np.random, dname)
    #     return x + (1 + 0.01 * distribution(**params))

    def tweak(self, qtt: float) -> float:
        try:
            return getattr(self, self.name)(qtt, **self.twparams)
        except AttributeError:
            print(
                f'The following tweak function does not exist : {self.name}. The result will not be modified.')
            return self.add(qtt, 0.0)


class EqTweaker:
    """
    This class represents all the tweak functions applied to one specific type of equipment in the network, on each of its quantities.
    For instance, it could contain a tweak function regarding the p_mw and another for the q_mvar values.

    Attributes
    ----------
    eqdata : pandas.DataFrame
        the data regarding this equipment type coming from the parameter files"""

    def __init__(self, eqdata: pd.DataFrame) -> None:
        # {'p_mw': TweakFct('noise', {args}), ...}
        self.tweaks = self.add_tweakfcts(eqdata)

    def __str__(self):
        return str(self.tweaks)

    def add_tweakfcts(self, data: pd.DataFrame) -> dict[str, TweakFct]:
        tweaks = {}
        for _, row in data.iterrows():
            tweaks[row['qtity_name']] = TweakFct(
                row['tweak_name'], row['tweak_args'])
        return tweaks

    def eqtweak(self, row: pd.Series):
        for key, val in self.tweaks.items():
            row[key] = val.tweak(row[key])
        return row


class NetTweaker:
    """
    This class reads from a set of parameter files and creates a DataFrame of EqTweakers, one for each equipment type and each parameter scenario.
    The initialisation doesn't require any argument as the parameters are set afterwards, with set_params.
    """

    def __init__(self):
        self.tweakersdf = pd.DataFrame(
            columns=['bus', 'line', 'load', 'gen', 'shunt', 'trafo'], dtype=object)

    def add_eqtweakers(self, filename: str) -> None:
        tweakersdict = {}
        data = pd.read_json(filename)
        for e in self.tweakersdf.columns:
            filtered = data[data.loc[:, 'equip_name'] == e]
            tweakersdict[e] = EqTweaker(filtered)
        self.tweakersdf = pd.concat(
            [self.tweakersdf, pd.DataFrame([tweakersdict])],
            ignore_index=True)

    def set_params(self, foldername: str) -> None:
        print(sorted(os.listdir(foldername)))
        for file in sorted(os.listdir(foldername)):
            self.add_eqtweakers(os.path.join(foldername, file))

    def apply_tweaks(self, net: pp.pandapowerNet, iterations=1) -> np.ndarray:
        res_net = np.empty(
            (iterations, len(self.tweakersdf)), dtype=pp.pandapowerNet)
        for i in range(iterations):
            print(f'Iteration {i+1}/{iterations}')
            for j, (_, row) in enumerate(self.tweakersdf.iterrows()):
                new_net = deepcopy(net)
                try:
                    for eqname, eqt in row.items():
                        eqlist = getattr(new_net, str(eqname))
                        eqlist = eqlist.apply(eqt.eqtweak, axis=1)
                        setattr(new_net, str(eqname), eqlist)
                    pp.runpp(new_net)
                except LoadflowNotConverged:
                    print(f'The network crashed : {row}')
                    new_net = deepcopy(net)
                    pp.runpp(new_net)
                res_net[i, j] = new_net
        return res_net


class ResDisplay:
    def __init__(self, initnet: pp.pandapowerNet) -> None:
        self.tables = ['bus', 'line', 'load', 'gen', 'shunt', 'trafo']
        self.fig, self.ax = plt.subplots(2, 3)
        self.initnet = initnet

    def euclid_display(self, resnets: np.ndarray) -> None:
        niter = len(resnets)
        nscen = len(resnets[0])
        for t in range(len(self.tables)):
            initdf = getattr(self.initnet, 'res_'+self.tables[t])
            nkeys = len(initdf.keys())
            tabdist = np.zeros((nkeys, nscen))
            for j in range(nscen):
                edist = np.array([0.0 for _ in range(nkeys)])
                for i in range(niter):
                    edist += euclid_compare(
                        initdf, getattr(resnets[i, j], 'res_'+self.tables[t]))
                for k in range(nkeys):
                    tabdist[k, j] = (edist/niter)[k]
            for d in tabdist:
                subplt = self.ax[t // 3, t % 3]
                subplt.plot(d)
                subplt.legend(initdf.keys())
                subplt.set_title(self.tables[t])
        plt.show()
