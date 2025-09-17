import os
import numpy as np
import pandas as pd
import pandapower as pp

from pandapower.converter import from_cim as cim2pp
from pandapower.auxiliary import LoadflowNotConverged


def read_cim(folder: str, files: list[str]) -> pp.pandapowerNet:
    """
    Converts CIM files to a pandapowerNet. See pandapower.converter.from_cim for more info.

    Parameters
    ----------
    folder : str
        The name of the folder containing the CIM files
    files : list[str]
        The CIM files (usually BaseCase and Boundary)
    """

    paths = [os.path.join(folder, f) for f in files]
    for p in paths:
        if not os.path.exists(p):
            raise UserWarning(f'The following path does not exist: {p}')
    return cim2pp.from_cim(file_list=paths)


def apply_normal_noise(net, params, loc, scale):
    for _, row in params.iterrows():
        eqlist = getattr(net, row['eq_type'])
        eqlist[row['qtt_type']
               ] += np.random.normal(loc, scale, size=len(eqlist))


def find_cap(net: pp.pandapowerNet, bus: int, init: float, step: float) -> float:
    """
    Runs a power flow on the net with an increasing load and stops as soon as the power flow fails.

    Parameters
    ----------
    net : pandapower.pandapowerNet
        The network on which we perform the power flow
    bus : int
        The bus on which the capacity calculation is performed
    init : float
        The initial value of the capacity
    step : float
        The increase step each time we run a new power flow

    Returns
    -------
    The available capacity at the specified bus, with a margin of the step size. 
    """

    cap_found = False
    pp.create_load(net, bus, p_mw=init, name='Capacity')
    while not cap_found:
        try:
            net.load.loc[net.load['name'] == 'Capacity', 'p_mw'] += step
            pp.runpp(net)
        except LoadflowNotConverged:
            cap_found = True
    return net.load.loc[net.load['name'] == 'Capacity', 'p_mw'] - step


def euclid(vec1, vec2) -> float:
    return np.sqrt(sum((x-y)**2 for x, y in zip(vec1, vec2)))


def euclid_compare(df1, df2) -> list[float]:
    res = []
    for key in df1.keys():
        try:
            res.append(euclid(df1[key], df2[key]))
        except TypeError:
            pass
    return res


def read_param_file(filename: str, nscen: int, paramtype: str) -> pd.DataFrame:
    data = pd.read_json(filename)
    return pd.DataFrame(data.loc[data['n_scenario'] == nscen, paramtype].iloc[0])
