import os
import tweakers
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


def apply_tweaks(net: pp.pandapowerNet, type: str, params: pd.DataFrame) -> None:
    """
    Applies various types of tweaks to a net, to any of the elements.
    The modifications are done in-place.

    Parameters
    ----------
    net : pandapower.pandapowerNet
        The network that is to be modified
    type : str ('fixed' or 'func')
        The type of modification
    params : pd.DataFrame
        The parameters used to describe the modifcations
    """

    error = Exception('Something went wrong')
    for _, row in params.iterrows():
        try:
            eqlist = getattr(net, row['eq_type'])
            match type:
                case 'fixed':
                    eqlist.loc[eqlist['origin_id'] == row['eq_id'],
                               row['qtt_type']] = row['qtt_value']
                case 'func':
                    try:
                        tweak_fct = getattr(tweakers, row['tweak_fct'])
                        eqlist[row['qtt_type']] = eqlist[row['qtt_type']].apply(
                            tweak_fct, **row['tweak_args'])
                    except AttributeError:
                        print(
                            f'The following Tweaker does not exist: {row['tweak_fct']}')
                        raise error
        except AttributeError:
            print(f'The equipment type {row['eq_type']} does not exist.')
            raise error
        except KeyError:
            print(f'The parameter dataframe does not have the right keys.')
            raise error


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
