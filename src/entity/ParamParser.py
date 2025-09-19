import numpy as np
import pandas as pd
import warnings as wn

from typing import Any


class ParamParser:
    """
        This class aims at parsing the file containing all the parameters for the modification of the net using the metafile to perform filters and checks.
        Once initialized, calling ParamParser.parse() should return a list containing all the parameters for each scenario, represented by a list of parameter dictionaries.

        Parameters
        ----------
        metafile : str
            the path to the JSON file containing the metadata regarding the parameters. See the README for the structure of the JSON

        Attributes
        ----------
        actions_df : dict[str, pandas.DataFrame]
            contains the meta parameters corresponding to the various actions: create, delete and tweak
        params_df : pandas.DataFrame
            contains all the parameters from the parameter file
        equip_dep : lis[str]
            contains the name of the actions that are equipment-dependent, meaning the arguments given are different for each equipment
        converters : dict[str, int]
            translation table between types in the meta file and python type converters
    """

    def __init__(self, metafile: str) -> None:
        self.equip_dep = ['create', 'transfer']
        self.actions_df = self.split_actions(metafile)
        self.converters = {
            'int': int,
            'float': float,
            'bool': bool,
            'text': str
        }

    def split_actions(self, filename: str) -> dict[str, pd.DataFrame]:
        actions = {}
        metadf = pd.read_json(filename)
        for a in metadf['action'].values:
            assert type(a) == str
            if a in self.equip_dep:
                # Filter metadf to get only the lines with action a, and explodes the arguments contained in eq_args
                tmp = pd.DataFrame(
                    metadf.loc[metadf['action'] == a, 'params'].iloc[0]).explode('eq_args')
                # If the action is transfer, there might be a list of elements in eq_name, so turns it into a string
                tmp['eq_name'] = tmp['eq_name'].apply(
                    lambda x: ' '.join(x) if isinstance(x, list) else x)
                # Recreates the dataframe by putting every argument in a column, and adds this dataframe to the actions dictionary
                actions[a] = pd.concat(
                    [tmp.drop('eq_args', axis=1), tmp['eq_args'].apply(pd.Series)], axis=1)
            else:
                actions[a] = pd.DataFrame(
                    metadf.loc[metadf['action'] == a, 'params'].iloc[0])
        return actions

    def parse(self, paramfile: str) -> list[list[dict]]:
        scenarios = []
        params_df = pd.read_csv(paramfile, sep=',')
        nscen = np.max(params_df['n_scenario'])
        for s in range(nscen):
            scenario_df = params_df.loc[params_df['n_scenario'] == s+1]
            params_list = []
            for _, row in scenario_df.iterrows():
                try:
                    params_list.append(self.parse_param_line(row))
                except (ValueError, KeyError) as e:
                    e.args = (
                        f"Parsing error in scenario {row['n_scenario']}: " + e.args[0],)
                    raise e
            scenarios.append(params_list)
        return scenarios

    def parse_param_line(self, row: pd.Series) -> dict[str, Any]:
        try:
            action, eqname = row['obf_action'], row['eq_name']
            meta = self.actions_df[action]
            argsdict = {'obf_action': action}
            if action in self.equip_dep:
                meta = meta.loc[meta['eq_name'].str.contains(eqname)]
                argsdict['eq_name'] = eqname
            for _, arg in meta.iterrows():
                try:
                    argsdict[arg['name']] = self.check_param(
                        row, arg['name'], arg)
                except ValueError as e:
                    raise e
            return argsdict
        except KeyError as e:
            e.args = (
                f"the value {row['obf_action']} might not be supported for obf_action",)
            raise e

    def check_param(self, row: pd.Series, argname: str, arg: pd.Series):
        argval = row[argname]
        if not arg['optn'] and pd.isna(argval):
            raise ValueError(f'the parameter {argname} is not optional!')
        elif arg['optn'] and pd.isna(argval):
            wn.warn(
                f'Warning: no value given for {argname}, switching to default value {arg['deft']}')
            return arg['deft']
        try:
            return self.converters[arg['type']](argval)
        except ValueError as e:
            if arg['optn']:
                wn.warn(
                    f'Warning: the parameter {argname} is of the wrong type, expected {arg['type']} got {type(argval).__name__}.'
                    f'Switching to the default value {arg['deft']}')
                return arg['deft']
            else:
                e.args = (
                    f'the parameter {argname} is of the wrong type, expected {arg['type']} got {type(argval).__name__}',)
                raise e
