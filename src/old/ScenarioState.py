import json
import hashlib
import numpy as np
import pandas as pd
import pypowsybl.network as nw

from typing import Any, Optional
from functools import total_ordering


class ScenarioState:
    def __init__(self, selections: pd.DataFrame, params: pd.DataFrame) -> None:
        self.selections = selections
        self.noise_params = params

    def __str__(self) -> str:
        res = "Selected elements: \n"
        res += f" - Topology: {self.selections['connected']}\n"
        res += f" - Noise: {self.selections['noisy']}\n"
        res += f"Noise params: \n{self.noise_params}"
        return res

    @classmethod
    def from_net(cls, net: nw.Network, filepath: str):
        tmp_sel = {}
        elts_to_select = ['line']

        for elt_name in elts_to_select:
            df: pd.DataFrame = getattr(net, f"get_{elt_name}s")()
            connected_cols = df.columns[df.columns.str.startswith('connected')]
            for idx in df.index:
                tmp_sel[(elt_name, idx)] = {
                    'connected': df.loc[idx, connected_cols].all(),
                    'noisy': False}

        index = pd.MultiIndex.from_tuples(
            tmp_sel.keys(), names=['elt_name', 'elt_id'])
        selections = pd.DataFrame(tmp_sel.values(), index=index, dtype=bool)

        noise_params = pd.read_csv(filepath)

        return cls(selections, noise_params)

    @classmethod
    def from_params(cls, net: nw.Network, noise_params: pd.DataFrame) -> "ScenarioState":
        tmp_sel = {}
        elts_to_select = ['line']

        for elt_name in elts_to_select:
            df: pd.DataFrame = getattr(net, f"get_{elt_name}s")()
            connected_cols = df.columns[df.columns.str.startswith('connected')]
            for idx in df.index:
                tmp_sel[(elt_name, idx)] = {
                    'connected': df.loc[idx, connected_cols].all(),
                    'noisy': False}

        index = pd.MultiIndex.from_tuples(
            tmp_sel.keys(), names=['elt_name', 'elt_id'])
        selections = pd.DataFrame(tmp_sel.values(), index=index, dtype=bool)
        return cls(selections, noise_params)

    @classmethod
    def from_json(cls, filepath: str) -> "ScenarioState":
        with open(filepath, 'r') as f:
            data = json.load(f)
            sel_flat = pd.DataFrame(data['selection']).transpose()
            selections = sel_flat.set_index(
                [sel_flat.columns[0], sel_flat.columns[1]])
            np_flat = pd.DataFrame(data['params']).transpose()
            noise_params = np_flat.set_index(np_flat.columns[0])
        return cls(selections, noise_params)

    def add_centralities(self, centralities):
        self.centralities = centralities

    def get_key(self) -> str:
        """
            Returns a hash key representing the state
        """
        payload_bytes = json.dumps(self._create_payload()).encode('utf-8')
        return hashlib.sha256(payload_bytes).hexdigest()

    def get_connected(self) -> list[str]:
        filtered = self.selections.loc[self.selections['connected']]
        return filtered.index.get_level_values('elt_id').unique().to_list()

    def get_noisy(self) -> list[str]:
        filtered = self.selections.loc[self.selections['noisy']]
        return filtered.index.get_level_values('elt_id').unique().to_list()

    def to_json(self):
        with open("data/scenario_state.json", 'w', encoding='utf-8') as f:
            json.dump(self._create_payload(), f, indent=4)

    def _create_payload(self) -> dict[str, dict]:
        def _norm_val(v: Any) -> Any:
            if pd.isna(v):
                return None
            try:
                f = float(v)
            except (ValueError, TypeError):
                return v
            return round(f, 6)

        sel_df = self.selections.sort_index().reset_index()
        np_df = self.noise_params.map(_norm_val).sort_index()

        payload = {
            "selection": sel_df.transpose().to_dict(),
            "params": np_df.transpose().to_dict()
        }
        return payload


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

    @property
    def score(self) -> float:
        if self.cap_dist != 0.0:
            return (2*self.topo_dist + 10*(self.noise_dist * self.noise_mag) - self.cap_dist) / self.cap_dist
        else:
            return np.exp(self.topo_dist + 10*(self.noise_dist * self.noise_mag))


if __name__ == '__main__':
    # net = load_network('data/init_net.zip', 'CGMES')
    # test = ScenarioState.from_net(net, 'data/params/noise_args2.csv')
    # print(test.get_noisy())
    test = ScenarioState.from_json('data/scenario_state.json')
    print(test.selections)
    print(test.noise_params)
