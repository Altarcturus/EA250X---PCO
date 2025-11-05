import json
import hashlib
import pandas as pd
import networkx as nx
import pypowsybl.network as nw
import matplotlib.pyplot as plt

from SimUtils import load_network


class ScenarioState:

    top_mod: pd.DataFrame
    # pd.DataFrame(columns=['action', 'elt_id'], dtype=str)
    val_mod: pd.DataFrame
    # pd.DataFrame(columns=['elt_name', 'arg_name', 'avg_loc', 'stdev_loc', 'avg_scale', 'stdev_scale'])

    def __init__(self, top_mod: pd.DataFrame, val_mod: pd.DataFrame) -> None:
        self.top_mod = top_mod
        self.val_mod = val_mod

    @classmethod
    def from_params(cls, top_file, val_file):
        top_mod = pd.read_csv(top_file)
        val_mod = pd.read_csv(val_file)
        return cls(top_mod, val_mod)

    def set_mod(self, type: str, mod: pd.DataFrame) -> None:
        if type == 'T':
            self.top_mod = mod
        elif type == 'V':
            self.val_mod = mod
        else:
            raise AttributeError(
                f"ScenarioState has no attribute named: {type}")

    def add_mod(self, type: str, mod) -> None:
        if type == 'T':
            self.top_mod.loc[len(self.top_mod)] = mod
        elif type == 'V':
            self.val_mod.loc[len(self.val_mod)] = mod
        else:
            raise KeyError(f"Unknown modification type: {type}")

    def get_key(self) -> str:
        payload = {
            "topology": self.top_mod.to_dict(),
            "noise": self.val_mod.to_dict()
        }
        return hashlib.sha256(json.dumps(payload).encode('utf-8')).hexdigest()

    def get_top_mod(self):
        return self.top_mod

    def get_val_mod(self):
        return self.val_mod
