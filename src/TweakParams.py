import os
import numpy as np
import pandas as pd
import pandapower as pp
import matplotlib.pyplot as plt

from utils import read_cim
from copy import deepcopy
from NetCompare import euclid_compare

# Merge TweakParams and tweakers ?


class TweakFct:
    def __init__(self, name, twargs):
        self.name = name
        self.twparams = twargs

    def add(self, x, y):
        return x + y

    def pct(self, x, rate):
        return x * (1 + rate/100)

    def noise(self, x, dname, **params):
        distribution = getattr(np.random, dname)
        return x + distribution(**params)

    def pct_noise(self, x, dname, **params):
        distribution = getattr(np.random, dname)
        return x + (1 + 0.01 * distribution(**params))

    def tweak(self, qtt: float) -> float:
        return getattr(self, self.name)(qtt, **self.twparams)


class EqTweaker:
    def __init__(self, eqdata: pd.DataFrame):
        # {'p_mw': TweakFct('noise', {args}), ...}
        self.tweaks = self.add_tweakfcts(eqdata)

    def add_tweakfcts(self, data: pd.DataFrame) -> dict[str, TweakFct]:
        tweaks = {}
        for _, row in data.iterrows():
            tweaks[row['qtity_name']] = TweakFct(
                row['tweak_name'], row['tweak_args'])
        return tweaks

    def eqtweak(self, row):
        for key, val in self.tweaks.items():
            row[key] = val.tweak(row[key])
        return row


class NetTweaker:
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

    def read_param_folder(self, foldername: str) -> None:
        for file in os.listdir(foldername):
            self.add_eqtweakers(os.path.join(foldername, file))

    def apply_tweaks(self, net: pp.pandapowerNet, iterations=1) -> np.ndarray:
        res_net = np.empty(
            (iterations, len(self.tweakersdf)), dtype=pp.pandapowerNet)
        for i in range(iterations):
            print(f'Iteration {i+1}/{iterations}')
            for j, (_, row) in enumerate(self.tweakersdf.iterrows()):
                new_net = deepcopy(net)
                for eqname, eqt in row.items():
                    eqlist = getattr(new_net, str(eqname))
                    eqlist = eqlist.apply(eqt.eqtweak, axis=1)
                    setattr(new_net, str(eqname), eqlist)
                pp.runpp(new_net)
                res_net[i, j] = new_net
        return res_net


class TweakCreator:
    def __init__(self) -> None:
        pass


class ResDisplay:
    def __init__(self, initnet) -> None:
        self.tables = ['bus', 'line', 'load', 'gen', 'shunt', 'trafo']
        self.fig, self.ax = plt.subplots(2, 3)
        self.initnet = initnet

    def euclid_display(self, resnets):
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


# Creating the net
folder = os.path.join(os.getcwd(), 'data/example_cim')
init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                             'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])


# Applying the tweaks to the data -> tweaks are applied once for now
tp = NetTweaker()
tp.read_param_folder('data/tweak_params')
res = tp.apply_tweaks(init_net, iterations=100)
pp.runpp(init_net)

# Displaying the results
rdisplay = ResDisplay(init_net)
rdisplay.euclid_display(res)
