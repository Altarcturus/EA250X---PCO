from typing import Any, Dict, List, Optional
from copy import deepcopy
import pandas as pd
import numpy as np
import random as rd
import pypowsybl.network as nw
import networkx as nx

from CapacityCalculator import CapacityCalculator
from old.ScenarioState_v2 import ScenarioState
from old.Obfuscator_v2 import Obfucsator
from SimData import SimData
from old.ScenarioScore import ScenarioScore
from SimUtils import load_network, minkowski_rel, graph_from_net
from RuntimeTracker import RuntimeTracker
from TopologyGraph import TopologyGraph

MAX_DISTANCE = 0.2


class BeamSearcher:
    def __init__(self, net: nw.Network) -> None:

        self.net = net
        self.topo_graph = graph_from_net(net)
        self.obfuscator = Obfucsator(net)
        self.calculator = CapacityCalculator(0.3, 0.1, MAX_DISTANCE)
        self.beam_width = 4
        self.cache: Dict[str, ScenarioScore] = {}

    def evaluate(self, state: ScenarioState) -> ScenarioScore:
        key = state.get_key()
        if key in self.cache:
            return self.cache[key]

        distances = []
        self.obfuscator.apply_state(state)
        for _ in range(10):
            obf_net = self.obfuscator.apply_noise()
            dist = self.calculator.analyse(obf_net)
            distances.append(dist)
            # if dist < 1.0:
            #     distances.append(dist)
            # else:
            #     distances = [1.0]
            #     break

        obf_sel = (len(state.get_choices_list('noise_choices')) +
                   len(state.get_choices_list('topo_choices')))
        obf_tot = (len(state.noise_choices) + len(state.topo_choices))

        score = ScenarioScore(
            sum(distances)/len(distances),
            obf_sel/obf_tot,
            state.noise_params.avg_pct.mean())

        self.obfuscator.remove_state()
        self.cache[key] = score

        return score

    def neighbours(self, state: ScenarioState) -> list[ScenarioState]:
        # Currently, there are 4 new neighbours every time
        neighs = []

        current_graph = graph_from_net(self.net)
        btw_ctr = nx.betweenness_centrality(current_graph)
        # cls_ctr = nx.closeness_centrality(current_graph)
        # e_btw_ctr = nx.edge_betweenness_centrality(current_graph)

        def get_connected_elts(net: nw.Network, vl_id):
            lines = net.get_lines()
            connected_lines = lines.loc[((lines['voltage_level1_id'] == vl_id) | (
                lines['voltage_level2_id'] == vl_id)) & (lines['connected1']) & (lines['connected2'])]

        low_ctr = {k: v for k, v in btw_ctr.items() if v < 0.3}
        candidates = get_connected_elts(
            self.net, np.random.choice(list(low_ctr.keys())))

        return neighs

    def search(self, depth: int, param_folder: str) -> tuple[ScenarioState, ScenarioScore]:

        self.obfuscator.create_fakes(param_folder)
        self.calculator.store_base_result(self.net)

        start_state = ScenarioState.from_net2(self.net, param_folder)
        start_score = self.evaluate(start_state)
        print(start_score)

        beam = [(start_state, start_score)]
        best = beam[0]

        for level in range(depth):
            print(f"Depth level {level}")
            candidates: list[tuple[ScenarioState, ScenarioScore]] = []
            for state, _ in beam:
                for nb in self.neighbours(state):
                    score = self.evaluate(nb)
                    candidates.append((nb, score))

            candidates.sort(key=lambda x: x[1].score, reverse=True)
            beam = [c for c in candidates[:self.beam_width]]
            if beam[0][1].score > best[1].score:
                print(f"New best: {best[1]}")
                best = beam[0]
                best[0].to_json()

        return best


if __name__ == '__main__':
    net = load_network('data/CIGRE_LV.zip', 'CIGRE')
    searcher = BeamSearcher(net)
    res = searcher.search(10, "data/params")
    print(res[0])
    print(res[1])
    # best_state = ScenarioState.from_json("data/scenario_state.json")
    # searcher.obfuscator.create_fakes("data/params")
    # searcher.calculator.store_base_result(net)
    # res = searcher.evaluate(best_state)
    # print(res)
