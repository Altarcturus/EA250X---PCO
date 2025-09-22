import os
import numpy as np
import pandas as pd
import pandapower as pp

from pandapower.converter import from_cim as cim2pp
from pandapower.auxiliary import LoadflowNotConverged


def read_cim(folder: str, files: list[str] = [], run_lf: bool = False) -> pp.pandapowerNet:
    """
    Converts CIM files to a pandapowerNet. See pandapower.converter.from_cim for more info.

    Parameters
    ----------
    folder : str
        The name of the folder containing the CIM files
    files : list[str] = []
        The CIM files (usually BaseCase and Boundary), if the list is empty we get al files from the folder
    run_lf : bool = False
        Whether to run the load flow on the converted network or not
    """
    
    flist = os.listdir(folder) if files == [] else files
    paths = [os.path.join(folder, f) for f in flist]
    for p in paths:
        if not os.path.exists(p):
            raise UserWarning(f'The following path does not exist: {p}')

    net = cim2pp.from_cim(file_list=paths)
    if run_lf:
        pp.runpp(net)
    return net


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
