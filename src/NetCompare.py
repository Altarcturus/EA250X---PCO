import pandas as pd

from copy import copy
from utils import euclid


class NetDisplay:
    def __init__(self) -> None:
        pass


def compare_df(df1: pd.DataFrame, df2):
    df3 = copy(df1)
    for key in df1.keys():
        try:
            # Here, we could implement pretty much any function to compare the two dataframes
            df3[key] = df2[key] - df1[key]
        except:
            pass
    return df3


def euclid_compare(df1, df2) -> list[float]:
    res = []
    for key in df1.keys():
        try:
            res.append(euclid(df1[key], df2[key]))
        except TypeError:
            pass
    return res


class NetCompare:
    def __init__(self) -> None:
        pass
