import hashlib
import json
import os
from typing import Any
import pandas as pd
import pypowsybl.network as nw
import random
import numpy as np


class ScenarioState:
    """
        This class represents a scenario state, i.e. a combination of topology choices, noise choices and noise parameters to be applied to a network.

        Attributes
        ----------
        topo_choices: pd.Series
            A series of booleans representing the topology choices
        noise_choices: pd.Series
            A series of booleans representing the noise choices
        noise_params: pd.DataFrame
            A dataframe containing the application parameters for the noise
    """
    topo_choices: pd.Series
    noise_choices: pd.Series
    noise_params: pd.DataFrame

    def __init__(self, topo_choices: pd.Series, noise_choices: pd.Series, noise_params: pd.DataFrame) -> None:
        self.topo_choices = topo_choices
        self.noise_choices = noise_choices
        self.noise_params = noise_params

    def __str__(self) -> str:
        res = "Selected elements: \n"
        selected_fakes = str(self.get_choices_list('topo_choices'))
        res += f" - Topology: {selected_fakes}\n"
        selected_noisy = str(self.get_choices_list('noise_choices'))
        res += f" - Noise: {selected_noisy}\n"
        res += f"Noise params: \n{self.noise_params}"
        return res

    @classmethod
    def from_json(cls, filepath: str) -> "ScenarioState":
        """
            Reads and creates the scenario state from a JSON file. 
        """
        # Reading the JSON file
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                payload = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"File not found: {filepath}")
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON format in {filepath}: {e}")

        # Intermediate fct to create the correct choices series
        def _retrieve_choices(name: str) -> pd.Series:
            res = {}
            try:
                for b in (True, False):
                    res.update(
                        {idx: b for idx in payload[name][str(b)]})
                return pd.Series(res).sort_index()
            except KeyError as e:
                raise KeyError(f"Unknown key in the retrieved payload: {e}")

        # Creating the attributes
        topo_choices = _retrieve_choices('topo')
        noise_choices = _retrieve_choices('noise')
        noise_params = pd.DataFrame(payload['noise_params'])

        return cls(topo_choices, noise_choices, noise_params)

    @classmethod
    def from_net(cls, net: nw.Network, params_folder: str):
        """
            Reads a pypowsybl net in InitialState and creates the corresponding ScenarioState
        """
        lines = net.get_lines()
        topo_choices = lines.connected1 | lines.connected2

        noise_choices = pd.Series(False, index=lines.index)
        noise_params = pd.read_csv(f"{params_folder}/noise_args2.csv")

        fake_idx = topo_choices[~topo_choices].index
        flip_idx = np.random.choice(fake_idx,
                                    size=int(len(fake_idx)*np.random.random()),
                                    replace=False)
        topo_choices.loc[flip_idx] = True
        noise_choices = noise_choices.combine(
            topo_choices.sample(frac=random.random()),
            lambda x, y: x or y, fill_value=False)

        return cls(topo_choices, noise_choices, noise_params)

    def _create_payload(self) -> dict[str, Any]:
        """
            Creates a JSON-like dict to be hashed or saved.
        """
        # Creating a dict with True and False as the two keys and element ids as values
        def _reorder(name: str) -> dict[str, list[str]]:
            choices: pd.Series = getattr(self, name)
            return {str(k): sorted(v.index) for k, v in choices.groupby(choices)}

        topo_sel = _reorder('topo_choices')
        noise_sel = _reorder('noise_choices')

        # Intermediate fct to normalise the values in the noise params
        def _norm_val(v: Any) -> Any:
            if pd.isna(v):
                return None
            try:
                f = float(v)
            except (ValueError, TypeError):
                return v
            return round(f, 6)

        # Returns a JSON like dict to be saved or hashed
        np_df = self.noise_params.map(_norm_val).sort_index()
        return {
            "topo": topo_sel,
            "noise": noise_sel,
            "noise_params": np_df.to_dict()
        }

    def get_key(self) -> str:
        """
            Returns a hash key representing the state
        """
        payload = self._create_payload()
        js = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(js.encode('utf-8')).hexdigest()

    def to_json(self) -> None:
        """
            Saves the state to a JSON file, in data/scenario_state.json
        """
        # Check that the data folder exists
        os.makedirs('data', exist_ok=True)

        payload = self._create_payload()
        with open("data/scenario_state.json", 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4)

    def get_choices_list(self, name) -> list[str]:
        try:
            choices: pd.Series = getattr(self, name)
            return list(choices[choices].index)
        except AttributeError as e:
            raise AttributeError(
                f"Unknown attribute {name} for ScenarioState object: {e}")

    def get_state(self) -> dict[str, pd.Series | pd.DataFrame]:
        return {
            "topo_choices": self.topo_choices,
            "noise_choices": self.noise_choices,
            "noise_params": self.noise_params
        }

    def align_noise_to_topo(self) -> None:
        for elt_id in self.noise_choices.index:
            if not self.topo_choices.loc[elt_id]:
                self.noise_choices.loc[elt_id] = False


if __name__ == "__main__":
    topo_choices = pd.Series([True, False, True], index=['L1', 'L2', 'L3'])
    noise_choices = pd.Series([False, True], index=['R1', 'R2'])
    noise_params = pd.DataFrame({
        'elt_name': ['resistor', 'resistor'],
        'arg_name': ['resistance', 'resistance'],
        'avg_pct': [0.2, 0.1],
        'scale': [0.02, 0.01]
    }, index=['R2', 'R1'])
    scenario_state = ScenarioState(topo_choices, noise_choices, noise_params)
    key1 = scenario_state.get_key()
    scenario_state.to_json()
    key2 = scenario_state.from_json('data/scenario_state.json').get_key()
    print(key1 == key2)
    print(scenario_state)
