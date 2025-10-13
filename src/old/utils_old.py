import numpy as np
import pandapower as pp

from pandapower.auxiliary import LoadflowNotConverged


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
