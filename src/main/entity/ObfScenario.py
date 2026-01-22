import json
import hashlib
import logging
import numpy as np
import pandas as pd

from pathlib import Path
from typing import Any, Dict, Set, Union
from functools import total_ordering
from entity.ObfNetwork import ObfNetwork, ElementType

logger = logging.getLogger('Logger')


class ScenarioState:

    """
    Represents the state of a scenario in the obfuscation process.

    This class encapsulates the selections of network elements and noise parameters
    used in the obfuscation scenario.

    Attributes:
        _selections (pd.DataFrame): DataFrame containing the selections of elements.
        _noise_params (pd.DataFrame): DataFrame containing the noise parameters.
    """

    _selections: pd.DataFrame
    _noise_params: pd.DataFrame

    def __init__(self, selections: pd.DataFrame, params: pd.DataFrame) -> None:
        """
        Initialize the ScenarioState.

        Args:
            selections (pd.DataFrame): DataFrame containing the selections of elements.
            params (pd.DataFrame): DataFrame containing the noise parameters.
        """
        self._selections = selections.sort_index()
        self._noise_params = params.sort_index()
        self._validate_dataframes()

    def __str__(self) -> str:
        """
        Return a string representation of the ScenarioState.

        Returns:
            str: String representation including selected elements and noise params.
        """
        res = "Selected elements: \n"
        res += f" - Topology: {self._selections[self._selections['connected']]}\n"
        res += f" - Noise: {self._selections[self._selections['noisy']]}\n"
        res += f"Noise params: \n{self._noise_params}"
        return res

    def __hash__(self) -> int:
        """
        Return the hash of the ScenarioState based on its key.

        Returns:
            int: Hash value.
        """
        return hash(self.get_key())

    def __eq__(self, other: object) -> bool:
        """
        Check equality with another object.

        Args:
            other (object): Object to compare with.

        Returns:
            bool: True if equal, False otherwise.
        """
        if not isinstance(other, ScenarioState):
            return False
        return self.get_key() == other.get_key()

    @property
    def selections(self) -> pd.DataFrame:
        """
        Get a copy of the selections DataFrame.

        Returns:
            pd.DataFrame: Copy of the selections DataFrame.
        """
        return self._selections.copy()

    @property
    def noise_params(self) -> pd.DataFrame:
        """
        Get a copy of the noise parameters DataFrame.

        Returns:
            pd.DataFrame: Copy of the noise parameters DataFrame.
        """
        return self._noise_params.copy()

    @classmethod
    def from_net(cls, net: ObfNetwork, nparams: pd.DataFrame) -> "ScenarioState":
        """
        Initialize the ScenarioState using an existing network and noise parameters.

        Args:
            net (ObfNetwork): The network to use to build the selection DataFrame.
            nparams (pd.DataFrame): The frame containing the noise parameters.

        Returns:
            ScenarioState: New instance of ScenarioState.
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
        Initialize the ScenarioState using a JSON representation.

        Args:
            filepath (Union[str, Path]): The path to the JSON file.

        Returns:
            ScenarioState: New instance of ScenarioState.

        Raises:
            ValueError: If the JSON is invalid.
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
        """
        Save the ScenarioState to a JSON file.

        Args:
            folder (Union[str, Path], optional): Folder to save the file. Defaults to 'data/states'.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)

        filepath = folder / f"{self.get_key()}.json"
        with filepath.open('w', encoding='utf-8') as f:
            json.dump(self.payload, f, indent=4, default=str)

    def get_key(self) -> str:
        """
        Returns a hash key representing the ScenarioState.

        Returns:
            str: SHA256 hash key.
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
        """
        Get the payload dictionary for JSON serialization.

        Returns:
            Dict[str, Dict]: Payload dictionary.
        """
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

        Args:
            key (str): Name of the column in selections to filter by.
            bool_flag (bool, optional): Whether to select rows where the column value is True. Defaults to True.

        Returns:
            Dict[ElementType, Set[str]]: Dictionary with ElementType keys and sets of corresponding unique IDs.

        Raises:
            KeyError: If the key is not found in selections.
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
            logger.error(
                f"Selection key '{key}' not found: {e}; returning empty dict.")
            return {}


@total_ordering
class ScenarioScore:
    """
    Represents the score of a scenario in the obfuscation process.

    This class encapsulates the obfuscation magnitude and results, and provides scoring calculations.

    Attributes:
        _coeff (float): Coefficient for scoring, default 1.0.
        _obf_mag (float): Obfuscation magnitude.
        _results (Dict[str, float]): Results dictionary.
    """

    _coeff: float = 1.0

    _obf_mag: float
    _results: Dict[str, float]

    def __init__(self, obf_mag: float, results: Dict[str, float]):
        """
        Initialize the ScenarioScore.

        Args:
            obf_mag (float): Obfuscation magnitude.
            results (Dict[str, float]): Results dictionary.
        """
        self._obf_mag = obf_mag
        self._results = results

    def __str__(self) -> str:
        """
        Return a string representation of the ScenarioScore.

        Returns:
            str: String representation including values and score.
        """
        res = "Values:\n"
        res += f" - obf_mag: {self._obf_mag:.3f}\n"
        res += f" - cap_dist: {self._results.get('Capacity_Distance', -1.0)}\n"
        res += f"Score: {self.score:.3f}"
        return res

    def __eq__(self, other: object) -> bool:
        """
        Check equality with another ScenarioScore based on score.

        Args:
            other (object): Object to compare with.

        Returns:
            bool: True if scores are equal.
        """
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score == other.score

    def __lt__(self, other: object) -> bool:
        """
        Check if this score is less than another.

        Args:
            other (object): Object to compare with.

        Returns:
            bool: True if this score is less.
        """
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score < other.score

    @classmethod
    def new(cls) -> "ScenarioScore":
        """
        Create a new ScenarioScore with default values.

        Returns:
            ScenarioScore: New instance with obf_mag=0.0 and empty results.
        """
        return cls(0.0, {})

    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "ScenarioScore":
        """
        Load a ScenarioScore from a JSON file.

        Args:
            filepath (Union[str, Path]): Path to the JSON file.

        Returns:
            ScenarioScore: Loaded instance.

        Raises:
            ValueError: If the JSON is invalid.
        """
        filepath = Path(filepath)

        try:
            with open(filepath, 'r') as f:
                results: Dict[str, float] = {}
                data = json.load(f)
                params = data['score']
                obf_mag = params.pop('obf_mag')
                for k, v in params.items():
                    results[k] = v
            return cls(obf_mag, results)

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error(f"Failed to load JSON from {filepath}: {e}")
            raise ValueError(f"Invalid ScenarioScore JSON: {e}") from e

    @classmethod
    def get_coeff(cls) -> float:
        """
        Get the current coefficient value.

        Returns:
            float: The coefficient.
        """
        return cls._coeff

    @classmethod
    def set_coeff(cls, value: float) -> None:
        """
        Set the coefficient value.

        Args:
            value (float): New coefficient value.
        """
        cls._coeff = value

    @property
    def coeff(self) -> float:
        """
        Get the coefficient.

        Returns:
            float: The coefficient.
        """
        return self._coeff

    @coeff.setter
    def coeff(self, value: float) -> None:
        """
        Set the coefficient.

        Args:
            value (float): New coefficient value.
        """
        self._coeff = value

    @property
    def score(self) -> float:
        """
        Calculate the score using Capacity_Distance.

        Returns:
            float: Calculated score.
        """
        A = self._obf_mag
        B = self._results.get('Capacity_Distance', 10.0)
        return A*np.exp(-self._coeff * np.sqrt(B))

    @property
    def new_score(self) -> float:
        """
        Calculate the new score using KPIs_Distance.

        Returns:
            float: Calculated new score.
        """
        A = self._obf_mag
        B = self._results.get('KPIs_Distance', 10.0)
        return A*np.exp(-self._coeff * np.sqrt(B))

    @property
    def payload(self):
        """
        Get the payload dictionary.

        Returns:
            Dict: Payload dictionary.
        """
        res = {
            'score': {
                'obf_mag': self._obf_mag,
                'Capacity_Distance': self._results['Capacity_Distance'],
                'score': self.score,
                'new_score': self.new_score
            }
        }
        return res


class ObfScenario:

    """
    Represents an obfuscation scenario.

    This class combines the state and score of a scenario.

    Attributes:
        _state (ScenarioState): The scenario state.
        _score (ScenarioScore): The scenario score.
    """

    _state: ScenarioState
    _score: ScenarioScore

    def __init__(self, state: ScenarioState, score: ScenarioScore) -> None:
        """
        Initialize the ObfScenario.

        Args:
            state (ScenarioState): The scenario state.
            score (ScenarioScore): The scenario score.
        """
        self._state = state
        self._score = score

    @classmethod
    def from_net(cls, net: ObfNetwork, nparams: pd.DataFrame) -> "ObfScenario":
        """
        Create an ObfScenario from a network and noise parameters.

        Args:
            net (ObfNetwork): The network.
            nparams (pd.DataFrame): Noise parameters.

        Returns:
            ObfScenario: New instance.
        """
        state = ScenarioState.from_net(net, nparams)
        score = ScenarioScore.new()
        return cls(state, score)

    @classmethod
    def from_json(cls, filepath: Union[str, Path]) -> "ObfScenario":
        """
        Load an ObfScenario from a JSON file.

        Args:
            filepath (Union[str, Path]): Path to the JSON file.

        Returns:
            ObfScenario: Loaded instance.
        """
        state = ScenarioState.from_json(filepath)
        score = ScenarioScore.from_json(filepath)
        return cls(state, score)

    @property
    def state(self) -> ScenarioState:
        """
        Get the scenario state.

        Returns:
            ScenarioState: The state.
        """
        return self._state

    @property
    def score(self) -> ScenarioScore:
        """
        Get the scenario score.

        Returns:
            ScenarioScore: The score.
        """
        return self._score

    def to_json(self, folder: Union[str, Path] = 'data/states') -> None:
        """
        Save the ObfScenario to a JSON file.

        Args:
            folder (Union[str, Path], optional): Folder to save. Defaults to 'data/states'.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        filepath = folder / f"{self._state.get_key()}.json"
        payload = self._state.payload | self._score.payload
        with filepath.open('w', encoding='utf-8') as f:
            json.dump(payload, f, indent=4, default=str)


if __name__ == '__main__':
    test = ObfScenario.from_json('data/scenario_state.json')
    print(test.state)
    print(test.score)
