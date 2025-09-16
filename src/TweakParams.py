import os
import numpy as np
import pandas as pd
import pandapower as pp
import matplotlib.pyplot as plt

from functools import partial
from utils import read_cim
from copy import deepcopy
from NetCompare import compare_df, euclid_compare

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

    def pct_noise(self, x, rate, dname, **params):
        distribution = getattr(np.random, dname)
        return x * (1 + rate/100 * distribution(**params))

    def tweak(self, qtt: float) -> float:
        return getattr(self, self.name)(qtt, **self.twparams)

# {'p_mw': TweakFct('noise', {args}), ...}


class EqTweaker:
    def __init__(self, eqdata: pd.DataFrame):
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
            columns=['load', 'shunt', 'gen', 'line', 'trafo'], dtype=object)

    def add_eqtweakers(self, filename: str) -> None:
        tweakersdict = {}
        data = pd.read_json(filename)
        for e in self.tweakersdf.columns:
            filtered = data[data.loc[:, 'equip_name'] == e]
            tweakersdict[e] = EqTweaker(filtered)
        self.tweakersdf = pd.concat([self.tweakersdf, pd.DataFrame(
            [tweakersdict])], ignore_index=True)

    def read_param_folder(self, foldername: str) -> None:
        for file in os.listdir(foldername):
            self.add_eqtweakers(os.path.join(foldername, file))

    def apply_tweaks(self, net: pp.pandapowerNet) -> list[pp.pandapowerNet]:
        res_net = []
        for _, row in self.tweakersdf.iterrows():
            new_net = deepcopy(net)
            for eqname, eqt in row.items():
                eqlist = getattr(new_net, str(eqname))
                eqlist = eqlist.apply(eqt.eqtweak, axis=1)
                setattr(new_net, str(eqname), eqlist)
            res_net.append(new_net)
        return res_net


# class Tweaker:
#     def __init__(self):
#         pass

#     def noise2(self, row, qtt, dname, **params):
#         distribution = getattr(np.random, dname)
#         row[qtt] += distribution(**params)
#         return row

#     def multitweak(self, row, params):
#         for key, val in params.items():
#             row[key] = val.tweak(row[key])
#         return row

#     def add(self, x, y):
#         return x + y

#     def percent(self, x, rate):
#         return x * (1+rate/100)

#     def noise(self, x, dname, **params):
#         distribution = getattr(np.random, dname)
#         return x + distribution(**params)

#     def apply_tweaks(self, net: pp.pandapowerNet, type: str, params: pd.DataFrame):
#         """
#         Applies various types of tweaks to a net, to any of the elements.
#         The modifications are done in-place.

#         Parameters
#         ----------
#         net : pandapower.pandapowerNet
#             The network that is to be modified
#         type : str ('fixed' or 'func')
#             The type of modification
#         params : pd.DataFrame
#             The parameters used to describe the modifcations
#         """

#         error = Exception('Something went wrong')
#         for _, row in params.iterrows():
#             try:
#                 eqlist = getattr(net, row['eq_type'])
#                 match type:
#                     case 'fixed':
#                         eqlist.loc[eqlist['origin_id'] == row['eq_id'],
#                                    row['qtt_type']] = row['qtt_value']
#                     case 'func':
#                         try:
#                             tweak_fct = getattr(self, row['tweak_fct'])
#                             eqlist[row['qtt_type']] = eqlist[row['qtt_type']].apply(
#                                 tweak_fct, **row['tweak_args'])
#                         except AttributeError:
#                             print(
#                                 f'The following Tweaker does not exist: {row['tweak_fct']}')
#                             raise error
#             except AttributeError:
#                 print(f'The equipment type {row['eq_type']} does not exist.')
#                 raise error
#             except KeyError:
#                 print(f'The parameter dataframe does not have the right keys.')
#                 raise error
#             pass


# class TweakParams:
#     def __init__(self):
#         self.params = pd.DataFrame(
#             columns=['load', 'gen', 'shunt', 'line', 'trafo'], dtype=object)

#     def add_param(self, eq, qtt, tweak_fct, twargs):
#         self.params.loc[len(self.params)] = [eq, qtt, partial(
#             getattr(Tweaker(), tweak_fct), **twargs)]
#         print(self.params)

#     def read_params(self, filename):
#         df = pd.read_json(filename)
#         print(df)
#         paramset = {}
#         for _, row in df.iterrows():
#             paramset[row['equip_name']] = partial(
#                 getattr(Tweaker(), row['tweak_name']), **row['tweak_args'])
#         pd.concat([self.params, pd.DataFrame([paramset])], ignore_index=True)
#         print(paramset)

folder = os.path.join(os.getcwd(), 'data/example_cim')
init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                             'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])


# Applying the tweaks to the data
tp = NetTweaker()
tp.read_param_folder('data/tweak_params')
res = tp.apply_tweaks(init_net)
pp.runpp(init_net)
print(init_net)
tables = ['bus', 'line', 'load', 'gen', 'shunt', 'trafo']
fig = plt.figure()
for t in range(len(tables)):
    initdf = getattr(init_net, 'res_'+tables[t])
    distances = [[] for _ in initdf.keys()]
    ax = fig.add_subplot(2, 3, t+1)

    for net in res:
        pp.runpp(net)
        netdf = getattr(net, 'res_'+tables[t])
        edist = euclid_compare(initdf, netdf)
        for k in range(len(distances)):
            distances[k].append(edist[k])
    for d in distances:
        ax.plot(d)
        ax.legend(initdf.keys())
plt.show()
