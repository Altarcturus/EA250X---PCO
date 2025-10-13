import pandas as pd
import pypowsybl.network as nw

from copy import deepcopy
from TopObf import TopologyObfuscator
from old.SimData import SimulationData


class NetworkModifier:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.scen_id = 'T000'
        self.modifications = pd.DataFrame(
            columns=['scenario_id', 'modif_name', 'elt_name', 'elt_id'],
            index=pd.RangeIndex(0, name='modifications'),
            dtype=str)
        self.move_scores: dict[str, pd.DataFrame] = {}

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[1:])+1
        self.scen_id = f'T{next_id:03d}'

    def get_modifications(self) -> pd.DataFrame:
        return self.modifications

    def modify(self, n_move: int, n_noise: int, sim_data: SimulationData, cap_calc) -> None:
        self.update_scen_id()
        mod_net = deepcopy(self.net)
        self.create_elts(mod_net)
        self.remove_elts(mod_net)
        self.calc_scores(mod_net)
        top_obf = TopologyObfuscator(
            mod_net, self.scen_id, self.move_scores[self.scen_id])
        for _ in range(n_move):
            top_obf.obfuscate(2, n_noise, sim_data, cap_calc)
        sim_data.save_record(top_obf.get_movements())

    def create_elts(self, net) -> None:
        self.modifications.loc[len(self.modifications)] = [
            self.scen_id, 'creation', 'load', 'test_id']

    def remove_elts(self, net) -> None:
        self.modifications.loc[len(self.modifications)] = [
            self.scen_id, 'deletion', 'load', 'test_id']

    def rec_score(self, scores: pd.DataFrame, init_bus: str, tmp_bus: str, lines_list: pd.DataFrame, count: int = 1) -> None:
        buses: pd.Series[str] = pd.concat(
            [lines_list.loc[lines_list['bus1_id'] == tmp_bus, 'bus2_id'],
             lines_list.loc[lines_list['bus2_id'] == tmp_bus, 'bus1_id']])
        for b2 in buses.values:
            old_score = scores.at[init_bus, b2]
            if isinstance(old_score, (int, float)) and ((pd.isna(old_score)) or (old_score < -count)):
                scores.at[init_bus, b2] = -count
                self.rec_score(scores, init_bus, b2, lines_list, count+1)

    def calc_scores(self, net: nw.Network) -> None:
        busids: list[str] = [bid for bid in net.get_buses()['name'].index]
        scores = pd.DataFrame(columns=busids, index=busids, dtype=int)
        lines_list = net.get_lines()
        for b in scores.columns:
            scores.loc[b, b] = 0.0
            self.rec_score(scores, b, b, lines_list)
        self.move_scores[self.scen_id] = scores
