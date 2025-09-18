import numpy as np
import pandas as pd

from typing import Any


class ParamParser:
    """
        This class aims at parsing the file containing all the parameters for the modification of the net using the metafile to perform filters and checks.
        Once initialized, calling ParamParser.parse() should return a list containing all the parameters for each scenario, represented by a list of parameter dictionaries.

        Attributes
        ----------
        actions_df : dict[str, pandas.DataFrame]
            contains the meta parameters corresponding to the various actions: create, delete and tweak
        params_df : pandas.DataFrame
            contains all the parameters from the parameter file
        scenarios : list[list[dict]]
            contains the clean parameter sets, ordered by scenario
        converters : dict[str, int]
            translation table between types in the meta file and python type converters
    """

    def __init__(self, metafile: str, paramfile: str) -> None:
        self.actions_df = self.split_actions(metafile)
        self.params_df = pd.read_csv(paramfile, delimiter=';')
        self.scenarios = []
        self.converters = {
            'int': int,
            'float': float,
            'bool': bool,
            'text': str
        }

    def split_actions(self, filename: str) -> dict[str, pd.DataFrame]:
        metadf = pd.read_json(filename)
        actions = {}
        for a in metadf['action'].values:
            assert type(a) == str
            if a == 'create':
                tmp = pd.DataFrame(
                    metadf.loc[metadf['action'] == a, 'params'].iloc[0]).explode('eq_args')
                actions[a] = pd.concat(
                    [tmp.drop('eq_args', axis=1), tmp['eq_args'].apply(pd.Series)], axis=1)
            else:
                actions[a] = pd.DataFrame(
                    metadf.loc[metadf['action'] == a, 'params'].iloc[0])
        return actions

    def parse(self) -> list[list[dict]]:
        nscen = np.max(self.params_df['n_scenario'])
        for s in range(nscen):
            self.scenarios.append(self.get_params(s+1))
        return self.scenarios

    def get_params(self, scenario: int) -> list[dict]:
        scenario_df: pd.DataFrame = self.params_df.loc[self.params_df['n_scenario'] == scenario]
        params_list = []
        for _, row in scenario_df.iterrows():
            params_list.append(self.parse_param_line(row))
        return params_list

    def parse_param_line(self, row: pd.Series) -> dict[str, Any]:
        action = row['obf_action']
        eqname = row['eq_name']
        meta = self.actions_df[action]
        argsdict = {'obf_action': action}
        if action == 'create':
            meta = meta.loc[meta['eq_name'] == eqname]
            argsdict['eq_name'] = eqname
        for _, arg in meta.iterrows():
            argname: str = arg['name']
            argval = row[argname] if not pd.isna(
                row[argname]) else arg['deft']
            try:
                argsdict[argname] = self.converters[arg['type']](argval)
            except ValueError:
                print(
                    f'Argument {argname} is of the wrong type: expected {arg['type']}, got {type(argval).__name__}')
        return argsdict
