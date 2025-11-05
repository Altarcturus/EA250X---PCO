from typing import Any, Dict, List, Optional
from copy import deepcopy
import pandas as pd
import numpy as np
import random as rd
import pypowsybl.network as nw
import networkx as nx
import matplotlib.pyplot as plt
import logging

from CapacityCalculator import CapacityCalculator
from ScenarioState import ScenarioState
from Obfuscator import Obfuscator
from SimData import SimData
from ScenarioScore import ScenarioScore, ScoreCalculator
from SimUtils import load_network, minkowski_rel
from RuntimeTracker import RuntimeTracker
from TopologyGraph import TopologyGraph

MAX_DISTANCE = 0.2
logger = logging.getLogger('Logger')
logger.setLevel('INFO')


class BeamSearcher:
    def __init__(self, net: nw.Network) -> None:

        self.net = net
        self.obfuscator = Obfuscator(net)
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

        score = self.scorer.calculate(state, distances)

        self.obfuscator.remove_state()
        self.cache[key] = score

        return score

    def neighbours(self, state: ScenarioState) -> list[ScenarioState]:
        # Currently, there are 4 new neighbours every time
        neighs = []

        self.obfuscator.apply_state(state, topo_only=True)
        topo_graph = TopologyGraph(self.net)
        t_chosen = topo_graph.choose_topo_flips(np.random.randint(1, 6))
        n_chosen = topo_graph.choose_noise_flips(np.random.randint(1, 10))
        self.obfuscator.remove_state(topo_only=True)

        t_idx = pd.IndexSlice[:, t_chosen]
        new_top_sel = state.selections.copy()
        new_top_sel.loc[t_idx,
                        'connected'] = ~new_top_sel.loc[t_idx, 'connected']
        new_top_sel.loc[t_idx, 'noisy'] = False
        new_state = ScenarioState(new_top_sel, state.noise_params.copy())
        neighs.append(new_state)

        n_idx = pd.IndexSlice[:, n_chosen]
        new_val_sel = state.selections.copy()
        new_val_sel.loc[n_idx, 'noisy'] = ~new_val_sel.loc[n_idx, 'noisy']
        new_state = ScenarioState(new_val_sel, state.noise_params.copy())
        neighs.append(new_state)

        # Modify the noise magnitude slightly
        np_up = state.noise_params.copy()
        np_up.avg_pct *= 1.1
        np_down = state.noise_params.copy()
        np_down.avg_pct *= 0.9
        neighs.append(ScenarioState(state.selections.copy(), np_up))
        neighs.append(ScenarioState(state.selections.copy(), np_down))

        return neighs

    def search(self, depth: int, param_folder: str) -> tuple[ScenarioState, ScenarioScore]:

        self.obfuscator.create_fakes(param_folder)
        self.calculator.store_base_result(self.net)

        start_state = ScenarioState.from_net(
            self.net, f"{param_folder}/noise_args2.csv")
        # start_score = self.evaluate(start_state)
        self.scorer = ScoreCalculator(start_state)
        start_score = ScenarioScore(0.0, 0.0, 0.0, 0.0)

        beam = [(start_state, start_score)]
        best = beam[0]

        for level in range(depth):
            logger.info(f"Depth level {level}")
            candidates: list[tuple[ScenarioState, ScenarioScore]] = []
            for state, _ in beam:
                for nb in self.neighbours(state):
                    score = self.evaluate(nb)
                    candidates.append((nb, score))

            candidates.sort(key=lambda x: x[1].score, reverse=True)
            beam = [c for c in candidates[:self.beam_width]]
            if beam[0][1].score > best[1].score:
                logger.info(f"New best: {best[1]}")
                best = beam[0]
                best[0].to_json()

        return best


if __name__ == '__main__':
    net = load_network('data/CIGRE_LV.zip', 'CIGRE')
    searcher = BeamSearcher(net)
    res = searcher.search(5, "data/params")
    print(res[0])
    print(res[1])
