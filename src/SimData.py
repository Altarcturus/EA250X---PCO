import os
import pandas as pd
import pypowsybl.network as nw

from typing import Callable, Any
from SimUtils import get_real_bus_id


class SimData:
    def __init__(self, net: nw.Network, param_folder: str) -> None:
        self.net = net
        self.modifications = self.read_modifications(param_folder)
        self.topo_choices = self.init_topo_choices()
        self.tweaks = self.init_tweaks()
        self.noise_choices = self.init_noise_choices(param_folder)
        self.cap_results = self.init_cap_results()

    def read_modifications(self, folder: str) -> dict[str, pd.DataFrame]:
        # Reads modifications from the files and creates the disconnected elements
        modifs = {}
        for fname in os.listdir(folder):
            if fname.endswith('creation.csv'):
                elt_name = fname.split('_')[0]
                creator = getattr(self.net, f'create_{elt_name}s')
                data = pd.read_csv(
                    f'data/params/{elt_name}_creation.csv', index_col='id')
                modifs[elt_name] = data
                creator(data)
        return modifs

    def init_topo_choices(self):
        return pd.DataFrame(columns=[i for df in self.modifications.values() for i in df.index], dtype=bool)

    def init_tweaks(self):
        return pd.DataFrame(columns=['elt_name', 'arg_name', 'avg_pct', 'scale'])

    def init_noise_choices(self, folder) -> pd.DataFrame:
        elts = []
        for elt_name in pd.read_csv(f'{folder}/noise_args.csv').elt_name.unique():
            elts += getattr(self.net, f'get_{elt_name}s')().index.to_list()
        return pd.DataFrame(columns=elts, dtype=bool)

    def init_cap_results(self) -> pd.DataFrame:
        selected_buses = self.net.get_buses().name.sample(frac=0.5).index
        bus_ids = [get_real_bus_id(bid, self.net)
                   for bid in selected_buses]
        return pd.DataFrame(columns=bus_ids, dtype=int)

    def get_net(self) -> nw.Network:
        return self.net

    def get_modifications(self) -> dict[str, pd.DataFrame]:
        return self.modifications

    def get_topo_choices(self) -> pd.DataFrame:
        return self.topo_choices

    def get_tweaks(self) -> pd.DataFrame:
        return self.tweaks

    def get_noise_choices(self) -> pd.DataFrame:
        return self.noise_choices

    def get_cap_results(self) -> pd.DataFrame:
        return self.cap_results

    def set_tweaks(self, val: pd.DataFrame) -> None:
        self.tweaks = val

    def update_data(self, name: str, func: Callable[..., Any], *args) -> Any:
        result = func(getattr(self, name), *args)
        if isinstance(result, tuple):
            # Expecting (DataFrame, other_value)
            df, *others = result
            setattr(self, name, df)
            if others:
                # Return the extra value(s), single or tuple
                return others[0] if len(others) == 1 else tuple(others)
            else:
                return None
        else:
            # Only DataFrame returned
            setattr(self, name, result)
            return None

    def save_data(self, folder: str):
        self.topo_choices.to_csv(f'{folder}/topo_choices.csv')
        self.tweaks.to_csv(f'{folder}/noise_values.csv')
        self.noise_choices.to_csv(f'{folder}/noise_choices.csv')
        self.cap_results.to_csv(f'{folder}/calc_results.csv')

