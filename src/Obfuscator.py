import pandas as pd
import pypowsybl.network as nw

from ScenarioAnalyser import ScenarioAnalyser


class Obfuscator:
    def __init__(self, net: nw.Network, scen_id: str, analyser: ScenarioAnalyser) -> None:
        self.net = net
        self.scen_id = scen_id
        self.analyser = analyser

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def obfuscate(self, n_scen: int, n_iter: int) -> None:
        pass
