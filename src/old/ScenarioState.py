import json
import hashlib
import logging
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Any, Optional, Dict, Set, Union
from functools import total_ordering
from Network import ObfNetwork, ElementType

logger = logging.getLogger('Logger')


class ScenarioState:

    _selections: pd.DataFrame
    _noise_params: pd.DataFrame

    def __init__(self, selections: pd.DataFrame, params: pd.DataFrame) -> None:
        self._selections = selections.sort_index()
        self._noise_params = params.sort_index()
        self._validate_dataframes()

    def __str__(self) -> str:
        res = "Selected elements: \n"
        res += f" - Topology: {self._selections[self._selections['connected']]}\n"
        res += f" - Noise: {self._selections[self._selections['noisy']]}\n"
        res += f"Noise params: \n{self._noise_params}"
        return res

    def __hash__(self) -> int:
        return hash(self.get_key())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScenarioState):
            return False
        return self.get_key() == other.get_key()

    @property
    def selections(self) -> pd.DataFrame:
        return self._selections.copy()

    @property
    def noise_params(self) -> pd.DataFrame:
        return self._noise_params.copy()

    @classmethod
    def from_net(cls, net: ObfNetwork, nparams: pd.DataFrame) -> "ScenarioState":
        """
            Initialise the ScenarioState using an existing network and some noise parameters.

            Parameters
            ----------
            net: ObfNetwork
                The network to use to build the selection DataFrame
            np: pd.DataFrame
                The frame containing the noise parameters
        """

        tmp_sel: Dict[tuple[str, str], Dict[str, Any]] = {}

        for etype in ElementType:
            try:
                df: pd.DataFrame = net.net_method(
                    f'get_{etype.value}s')().copy()
                connected_cols = df.columns[df.columns.str.startswith(
                    'connected')]
                for idx in df.index:
                    tmp_sel[(etype.name, idx)] = {
                        'connected': df.loc[idx, connected_cols].all(),
                        'noisy': False}
            except Exception as e:
                logger.warning(
                    f"Failed to process {etype}: {e} ; skipping")
                continue

        index = pd.MultiIndex.from_tuples(
            tmp_sel.keys(), names=['elt_type', 'elt_id'])
        selections = pd.DataFrame(tmp_sel.values(), index=index, dtype=bool)

        return cls(selections, nparams)

    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "ScenarioState":
        """
            Initialise the ScenarioState using an JSON represetnation of it.

            Parameters
            ----------
            filepath: str
                The path to the JSON file
        """
        filepath = Path(filepath)

        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                sel_flat = pd.DataFrame(data['selection']).T
                selections = sel_flat.set_index(
                    [sel_flat.columns[0], sel_flat.columns[1]])
                np_flat = pd.DataFrame(data['params']).T
                noise_params = np_flat.set_index(np_flat.columns[0])

            return cls(selections, noise_params)

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Failed to load JSON from {filepath}: {e}")
            raise ValueError(f"Invalid ScenarioState JSON: {e}") from e

    def to_json(self, folder: Union[str, Path] = 'data/states') -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        filepath = folder / f"{self.get_key()}.json"
        with filepath.open('w', encoding='utf-8') as f:
            json.dump(self.payload, f, indent=4, default=str)

    def get_key(self) -> str:
        """
            Returns a hash key representing the ScenarioState
        """
        payload_bytes = json.dumps(self.payload).encode('utf-8')
        return hashlib.sha256(payload_bytes).hexdigest()

    def _validate_dataframes(self) -> None:
        """
            Validate DataFrame structure and types.
        """
        if not isinstance(self._selections.index, pd.MultiIndex):
            raise ValueError(
                "Selections must have MultiIndex (elt_type, elt_id)")
        if len(self._selections.index.names) != 2 or set(self._selections.index.names) != {'elt_type', 'elt_id'}:
            raise ValueError(
                "Selections index must be named ['elt_type', 'elt_id']")

    @property
    def payload(self) -> Dict[str, Dict]:
        def _norm_val(v: Any) -> Any:
            if pd.isna(v):
                return None
            try:
                f = float(v)
            except (ValueError, TypeError):
                return v
            return round(f, 6)

        sel_df = self._selections.sort_index().reset_index()
        np_df = self._noise_params.map(_norm_val).sort_index()

        payload = {
            "selection": sel_df.T.to_dict(),
            "params": np_df.T.to_dict()
        }
        return payload

    def get_selection(self, key: str, bool_flag: bool = True) -> Dict[ElementType, Set[str]]:
        """
            Return a dictionary mapping ElementType to sets of affected IDs based on a boolean column selection.

            Parameters
            ----------
            key : str
                Name of the column in `self.selections` to filter by.
            bool_flag : bool, optional
                Whether to select rows where the column value is True (default) or False.

            Returns
            -------
            Dict[ElementType, Set[str]]
                Dictionary with ElementType keys and sets of corresponding unique second-level index IDs.
        """

        try:
            res_dict = {}
            mask = self._selections[key]
            filtered = self._selections.loc[mask if bool_flag else ~mask]

            for etype, data in filtered.groupby(level=0):
                elt_key = ElementType[etype]  # type: ignore
                res_dict[elt_key] = set(
                    data.index.get_level_values(1).unique())
            return res_dict

        except KeyError as e:
            logger.exception(
                f"Selection key '{key}' not found: {e}; returning empty dict.")
            return {}


@total_ordering
class ScenarioScore:
    def __init__(self, topo_dist: float, ctrs_dist: float, noise_dist: float, noise_mag: float, cap_dist: float):
        self.topo_dist = topo_dist
        self.ctrs_dist = ctrs_dist
        self.noise_dist = noise_dist
        self.noise_mag = noise_mag
        self.cap_dist = cap_dist

    def __str__(self) -> str:
        res = "Values:\n"
        res += f" - distance: {self.cap_dist:.3f}\n"
        res += f" - centralities: {self.ctrs_dist:.3f}\n"
        res += f" - obf_topo: {self.topo_dist:.3f}\n"
        res += f" - obf_noise: {self.noise_dist:.3f}\n"
        res += f" - noise_mag: {self.noise_mag:.3f}\n"
        res += f"Score: {self.score:.3f}"
        return res

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score == other.score

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score < other.score

    @classmethod
    def new(cls):
        return cls(0.0, 0.0, 0.0, 0.0, 0.0)

    # @property
    # def score(self) -> float:
    #     if self.cap_dist != 0.0:
    #         return (2*self.topo_dist + 10*(self.noise_dist * self.noise_mag) - self.cap_dist) / self.cap_dist
    #     else:
    #         return np.exp(self.topo_dist + 10*(self.noise_dist * self.noise_mag))

    @property
    def score(self, k: float = 0.7) -> float:
        A = self.topo_dist + self.noise_dist * self.noise_mag
        B = self.cap_dist
        return A*np.exp(-k * np.sqrt(B))

    @property
    def payload(self):
        res = {
            'score': {
                'topo_dist': self.topo_dist,
                'noise_dist': self.noise_dist,
                'noise_mag': self.noise_mag,
                'cap_dist': self.cap_dist,
                'score': self.score
            }
        }
        return res


class ObfScenario:

    _state: ScenarioState
    _score: ScenarioScore

    def __init__(self, state, score) -> None:
        self._state = state
        self._score = score

    @classmethod
    def from_net(cls, net, nparams):
        state = ScenarioState.from_net(net, nparams)
        score = ScenarioScore.new()
        return cls(state, score)

    @property
    def state(self):
        return self._state

    @property
    def score(self):
        return self._score

    def to_json(self, folder: Union[str, Path] = 'data/states') -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        filepath = folder / f"{self._state.get_key()}.json"
        payload = self._state.payload | self._score.payload
        with filepath.open('w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4, default=str)


if __name__ == '__main__':
    # net = load_network('data/init_net.zip', 'CGMES')
    # test = ScenarioState.from_net(net, 'data/params/noise_args2.csv')
    # print(test.get_noisy())
    test = ScenarioState.from_json('data/scenario_state.json')
    print(test._selections)
    print(test._noise_params)
