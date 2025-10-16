from typing import Any, Callable, TypeVar
import pandas as pd
import pypowsybl.network as nw

from SimUtils import get_real_bus_id

class SimData:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.modifications = {}
        self.topo_choices = pd.DataFrame(dtype=bool)
        self.tweaks = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale'])
        self.noise_choices = self.init_noise_choices()
        self.cap_results = self.init_cap_results()
    
    def init_noise_choices(self) -> pd.DataFrame:
        return pd.DataFrame(columns=[f'{eid}_N' for eid in self.net.get_lines().index], dtype=bool)
    
    def init_cap_results(self) -> pd.DataFrame:
        bus_ids = [get_real_bus_id(bid, self.net)
                   for bid in self.net.get_buses().name.index]
        return pd.DataFrame(columns=bus_ids, dtype=int)

    def get_net(self) -> nw.Network:
        return self.net
    
    def get_topo_choices(self):
        return self.topo_choices

    def get_tweaks(self):
        return self.tweaks
    
    def get_noise_choices(self) -> pd.DataFrame:
        return self.noise_choices
    
    def get_cap_results(self):
        return self.cap_results

    def update_data(self, name: str, func: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
        setattr(self, name, func(getattr(self, name)))
