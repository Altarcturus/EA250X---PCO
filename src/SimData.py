import os
import pandas as pd
import pypowsybl.network as nw

from typing import Callable
from SimUtils import get_real_bus_id


class SimData:
    def __init__(self, net: nw.Network, param_folder: str) -> None:
        self.net = net
        self.modifications = self.read_modifications(param_folder)
        self.topo_choices = self.init_topo_choices()
        self.tweaks = self.init_tweaks()
        self.noise_choices = self.init_noise_choices()
        self.cap_results = self.init_cap_results()

    def init_topo_choices(self):
        return pd.DataFrame(columns=self.get_modified_ids(), dtype=bool)

    def init_tweaks(self):
        return pd.DataFrame(columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale'])

    def init_noise_choices(self) -> pd.DataFrame:
        return pd.DataFrame(columns=[f'{eid}_N' for eid in self.net.get_lines().index], dtype=bool)

    def init_cap_results(self) -> pd.DataFrame:
        bus_ids = [get_real_bus_id(bid, self.net)
                   for bid in self.net.get_buses().name.index]
        return pd.DataFrame(columns=bus_ids, dtype=int)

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

    def get_net(self) -> nw.Network:
        return self.net

    def get_modifications(self) -> dict[str, pd.DataFrame]:
        return self.modifications

    def get_modified_ids(self) -> list[str]:
        return [i for df in self.modifications.values() for i in df.index]

    def get_topo_choices(self) -> pd.DataFrame:
        return self.topo_choices

    def get_tweaks(self) -> pd.DataFrame:
        return self.tweaks

    def get_noise_choices(self) -> pd.DataFrame:
        return self.noise_choices

    def get_cap_results(self) -> pd.DataFrame:
        return self.cap_results

    def update_data(self, name: str, func: Callable[..., pd.DataFrame], *args) -> None:
        setattr(self, name, func(getattr(self, name), *args))

    def save_net(self) -> None:
        self.net.save('data/obf_net/obf_net.xml', format='CGMES')
