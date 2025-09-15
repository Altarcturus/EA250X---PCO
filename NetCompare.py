import pandas as pd

from copy import copy


class NetDisplay:
    def __init__(self):
        pass


def compare_df(df1: pd.DataFrame, df2):
    df3 = copy(df1)
    for index, row in df1.iterrows():
        for key in row.keys():
            try:
                df3.iloc[index][key] = df2.iloc[index][key] - row[key]
            except TypeError:
                pass
    print(df3)
    return df3
