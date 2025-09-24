import os
import numpy as np
import pandas as pd
import pandapower as pp

from typing import Callable
from pandapower.converter import from_cim as cim2pp


# Data-reading functions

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


# Distance functions

def manhattan(vec1: pd.Series, vec2: pd.Series) -> float:
    return sum(np.abs(x-y) for x, y in zip(vec1, vec2))


def euclid(vec1: pd.Series, vec2: pd.Series) -> float:
    return np.sqrt(sum((x-y)**2 for x, y in zip(vec1, vec2)))


def chebishev(vec1: pd.Series, vec2: pd.Series) -> float:
    return max(np.abs(x-y) for x, y in zip(vec1, vec2))


def minkowski(p: int, vec1: pd.Series, vec2: pd.Series) -> float:
    return (sum(np.abs(x-y)**p for x, y in zip(vec1, vec2)))**(1/p)


def dist_rel(distfunc: Callable, vec1: pd.Series, vec2: pd.Series) -> float:
    mag = sum(np.sqrt(sum(x**2 for x in v)) for v in [vec1, vec2])
    if mag != 0.0:
        return 2*distfunc(vec1, vec2)/(mag)
    else:
        return 0.0
