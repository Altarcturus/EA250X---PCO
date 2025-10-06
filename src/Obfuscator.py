import pandas as pd
import pypowsybl.network as nw


class Obfuscator:
    def __init__(self, net, scen_id) -> None:
        self.net = net
        self.scen_id = scen_id
        self.obf_params = pd.DataFrame()

    def update_scen_id(self, level: int):
        next_id = int(self.scen_id[1+5*level:])+1
        self.scen_id = f'{self.scen_id[:1+5*level]}{next_id:03d}'

    def get_params(self) -> pd.DataFrame:
        return self.obf_params

    def obfuscate(self):
        pass
