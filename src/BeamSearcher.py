import pandas as pd
import numpy as np
import random as rd
import pypowsybl.network as nw
import networkx as nx
import matplotlib.pyplot as plt
import logging
import json

from typing import Any, Dict, List, Optional
from CapacityCalculator import CapacityCalculator
from ScenarioState import ScenarioState, ScenarioScore
from Obfuscator import Obfuscator
from SimUtils import load_network, minkowski_rel
from TopologyGraph import TopologyGraph

MAX_DISTANCE = 0.2
logger = logging.getLogger('Logger')


class BeamSearcher:
    def __init__(self, net: nw.Network, obfuscator: Obfuscator, calculator: CapacityCalculator, start_state: ScenarioState, beam_params: Dict[str, int]):
        self.net = net
        self.obfuscator = obfuscator
        self.calculator = calculator
        self.start_state = start_state
        self.beam_params = beam_params
        self.cache: Dict[str, ScenarioScore] = {}
        self.start_score = ScenarioScore(0.0, 0.0, 0.0, 0.0)

    @classmethod
    def read_json(cls, filepath: str) -> "BeamSearcher":
        with open(filepath, 'r') as f:
            params = json.load(f)
            beam_params = params['beam']
            net = load_network(**params['network'])

            cap_calc = CapacityCalculator(**params['cap_load'])
            cap_calc.store_base_result(net)

            obfuscator = Obfuscator(net)
            topo_params = pd.DataFrame(params['topo'])
            obfuscator.create_fake_elts(topo_params)

            noise_params = pd.DataFrame(params['noise'])
            start_state = ScenarioState.from_params(net, noise_params)

        return cls(net, obfuscator, cap_calc, start_state, beam_params)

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
        self.obfuscator.remove_state()

        topo_dist = minkowski_rel(
            self.start_state.selections['connected'], state.selections['connected'], p=1)
        noise_dist = sum(state.selections['noisy'])/len(state.selections)
        noise_mag = state.noise_params.avg_pct.mean()/100
        cap_dist = sum(distances)/len(distances)

        score = ScenarioScore(topo_dist, noise_dist, noise_mag, cap_dist)
        self.cache[key] = score

        return score

    def neighbours(self, state: ScenarioState) -> list[ScenarioState]:
        # Currently, there are 4 new neighbours every time -> beam_width
        neighs = []

        self.obfuscator.apply_state(state, topo_only=True)
        topo_graph = TopologyGraph(self.net)
        t_chosen = topo_graph.choose_topo_flips(
            np.random.randint(1, self.beam_params['topo_max_speed']+1))
        n_chosen = topo_graph.choose_noise_flips(
            np.random.randint(1, self.beam_params['noise_max_speed']+1))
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

    def search(self, depth: Optional[int] = None, width: Optional[int] = None) -> tuple[ScenarioState, ScenarioScore]:

        beam = [(self.start_state, self.start_score)]
        best = beam[0]
        beam_depth = self.beam_params['dft_depth'] if depth is None else depth
        beam_width = self.beam_params['dft_width'] if width is None else width

        print("Searching ...")
        for level in range(beam_depth):
            logger.info(f"Depth level {level}")
            candidates: list[tuple[ScenarioState, ScenarioScore]] = []
            for state, _ in beam:
                for nb in self.neighbours(state):
                    score = self.evaluate(nb)
                    candidates.append((nb, score))

            candidates.sort(key=lambda x: x[1].score, reverse=True)
            beam = [c for c in candidates[:beam_width]]
            if beam[0][1] > best[1]:
                logger.info(f"New best: {best[1]}")
                best = beam[0]
                best[0].to_json()

        return best


if __name__ == '__main__':
    # logger.setLevel('INFO')
    # net = load_network('data/CIGRE_LV_3.zip', 'CIGRE')
    # searcher = BeamSearcher(net, "data/params")
    # res = searcher.search(depth=4)
    # print(res[0])
    # print(res[1])
    searcher = BeamSearcher.read_json('data/params/search_params.json')
    res = searcher.search()
    print(res[0])
    print(res[1])
