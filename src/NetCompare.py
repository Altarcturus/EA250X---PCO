import pandas as pd

from copy import copy


class NetDisplay:
    def __init__(self):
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
