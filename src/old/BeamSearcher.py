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
from SimUtils import load_network, minkowski
from TopologyGraph import TopologyGraph
from ScenarioGraph import ScenarioGraph

MAX_DISTANCE = 0.2
logger = logging.getLogger('Logger')


class BeamSearcher:
    def __init__(self, net: nw.Network, obfuscator: Obfuscator, calculator: CapacityCalculator, start_state: ScenarioState, beam_params: Dict[str, int]):
        self.net = net
        self.obfuscator = obfuscator
        self.calculator = calculator
        self.start_state = start_state
        self.start_graph = ScenarioGraph(net)
        self.beam_params = beam_params
        self.start_score = ScenarioScore(0.0, 0.0, 0.0, 0.0, 0.0)
        self.cache = self.init_cache()
        self.cache_count = 0
        self.eval_count = 0
        # self.sensitivity = ([], [])
        self.sensitivity = pd.DataFrame(
            columns=['Capacity', 'CF_Betweenness', 'TV_Closeness', 'CF_Closeness', 'Laplacian', 'Avg_Ctrs',
                     'CF_Edge_Betweenness', 'Edge_Laplacian', 'Avg_Edge_Ctrs', 'Topo_Dist', 'Noise', 'Score'])

    @classmethod
    def read_json(cls, filepath: str) -> "BeamSearcher":
        with open(filepath, 'r') as f:
            params = json.load(f)
            beam_params = params['beam']
            net = load_network(**params['network'])

            cap_calc = CapacityCalculator(net=net, **params['cap_load'])
            # cap_calc.store_base_result(net)

            obfuscator = Obfuscator(net)
            topo_params = pd.DataFrame(params['topo'])
            noise_params = pd.DataFrame(params['noise'])

            obfuscator.create_fake_elts(topo_params)
            start_state = ScenarioState.from_params(net, noise_params)

        return cls(net, obfuscator, cap_calc, start_state, beam_params)

    def init_cache(self) -> Dict[str, tuple[ScenarioGraph, ScenarioScore]]:
        return {self.start_state.get_key(): (self.start_graph, self.start_score)}

    def evaluate(self, state: ScenarioState) -> tuple[ScenarioGraph, ScenarioScore]:
        key = state.get_key()
        self.eval_count += 1
        if key in self.cache:
            print('Using cache !')
            self.cache_count += 1
            return self.cache[key]

        distances = []
        self.obfuscator.load_state(state)
        self.obfuscator.apply_state(state_flag='TOPO')
        graph = ScenarioGraph(self.net)
        self.obfuscator.apply_state(state_flag='NOISE')
        for _ in range(10):
            obf_net = self.obfuscator.apply_noise()
            dist = self.calculator.analyse(obf_net)
            distances.append(dist)
        self.obfuscator.remove_state()

        topo_dist = minkowski(
            self.start_state.selections['connected'], state.selections['connected'], p=1)

        test_buses = list(self.calculator.get_test_buses())
        cfbtw_ctrs_dist = graph.distance(
            'NODE', 'CF_Betweenness', test_buses, self.start_graph)
        tvcls_ctrs_dist = graph.distance(
            'NODE', 'TV_Closeness', test_buses, self.start_graph)
        cfcls_ctrs_dist = graph.distance(
            'NODE', 'CF_Closeness', test_buses, self.start_graph)
        lap_ctrs_dist = graph.distance(
            'NODE', 'Laplacian', test_buses, self.start_graph)
        avg_ctrs_dist = graph.distance(
            'NODE', 'mean', test_buses, self.start_graph)
        avg_ctrs_dist2 = float(np.mean(
            [cfbtw_ctrs_dist, tvcls_ctrs_dist, cfcls_ctrs_dist, lap_ctrs_dist]))

        btw_edge_ctrs_dist = graph.distance(
            'EDGE', 'CF_Betweenness', test_buses, self.start_graph)
        lap_edge_ctrs_dist = graph.distance(
            'EDGE', 'Laplacian', test_buses, self.start_graph)
        avg_edge_ctrs_dist = graph.distance(
            'EDGE', 'mean', test_buses, self.start_graph)

        noise_dist = sum(state.selections['noisy'])/len(state.selections)
        noise_mag = state.noise_params.avg_pct.mean()/100
        cap_dist = sum(distances)/len(distances)

        score = ScenarioScore(topo_dist, avg_ctrs_dist2,
                              noise_dist, noise_mag, cap_dist)
        self.cache[key] = graph, score
        print(score)

        # self.sensitivity[0].append(cap_dist)
        # self.sensitivity[1].append(ctrs_dist)
        self.sensitivity.loc[len(self.sensitivity)] = {
            'Capacity': cap_dist,
            'CF_Betweenness': cfbtw_ctrs_dist,
            'TV_Closeness': tvcls_ctrs_dist,
            'CF_Closeness': cfcls_ctrs_dist,
            'Laplacian': lap_ctrs_dist,
            'Avg_Ctrs': avg_ctrs_dist2,
            'CF_Edge_Betweenness': btw_edge_ctrs_dist,
            'Edge_Laplacian': lap_edge_ctrs_dist,
            'Avg_Edge_Ctrs': avg_edge_ctrs_dist,
            'Topo_Dist': topo_dist,
            'Noise': 10*noise_dist*noise_mag,
            'Score': score.score
        }

        return graph, score

    def neighbours(self, state: ScenarioState) -> list[ScenarioState]:
        # Currently, there are 4 new neighbours every time -> beam_width
        neighs = []
        graph = self.cache[state.get_key()][0]
        for _ in range(1):
            self.obfuscator.load_state(state)
            self.obfuscator.apply_state(state_flag='TOPO')
            # topo_graph = TopologyGraph(self.net)
            t_chosen = graph.choose_topo_flips(self.net,
                                               np.random.randint(1, self.beam_params['topo_max_speed']+1))
            n_chosen = graph.choose_noise_flips(self.net,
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

    def search(self, depth: Optional[int] = None, width: Optional[int] = None) -> tuple[ScenarioState, ScenarioGraph, ScenarioScore]:

        beam = [(self.start_state, self.start_graph, self.start_score)]
        best = beam[0]
        beam_depth = self.beam_params['dft_depth'] if depth is None else depth
        beam_width = self.beam_params['dft_width'] if width is None else width

        print("Searching ...")
        for level in range(beam_depth):
            logger.info(f"Depth level {level}")
            candidates: list[tuple[ScenarioState,
                                   ScenarioGraph, ScenarioScore]] = []
            for state, _, _ in beam:
                for nb in self.neighbours(state):
                    graph, score = self.evaluate(nb)
                    candidates.append((nb, graph, score))

            # candidates.sort(key=lambda x: x[2].score, reverse=True)
            rd.shuffle(candidates)
            beam = [c for c in candidates[:beam_width]]
            if beam[0][2] > best[2]:
                # logger.info(f"New best: {best[1]}")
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
    sensitivity = searcher.sensitivity
    # print(res[0])
    # print(res[1])
    # print(res[2])
    # print(searcher.sensitivity)
    print(
        f"Cache has been used {searcher.cache_count} times over {searcher.eval_count} evaluations.")

    # ['Capacity', 'CF_Betweenness', 'TV_Closeness', 'CF_Closeness', 'Laplacian', 'Avg_Ctrs', 'CF_Edge_Betweenness', 'Edge_Laplacian', 'Avg_Edge_Ctrs']
    # sensitivity = pd.read_csv('data/sensitivity17.csv', index_col='id')
    # sensitivity.to_csv('data/sensitivity17.csv', mode='w', header=True)
    print(sensitivity)
    sensitivity['Capacity'] *= 100
    sensitivity.plot(x='Capacity', y='Avg_Ctrs', kind='scatter', s='Score')
    plt.xlim(0, 55)
    # sensitivity.plot(x='Capacity', y='Avg_Ctrs', kind='scatter', s='Score')
    # plt.xlim(0, 55)
    plt.show()

    sensitivity['Ctrs_Cat'] = np.floor(sensitivity['Avg_Ctrs']*10)/10

    avgs = []
    for _, data in sensitivity.groupby('Ctrs_Cat'):
        avgs.append(data.max().Capacity)
    plt.plot(range(0, len(avgs)), avgs)
    # sensitivity = pd.read_csv('data/sensitivity7.csv')
    # sensitivity.to_csv('data/sensitivity7.csv', mode='w', header=True)
    # sensitivity.plot(x='Capacity', y='Avg_Ctrs', kind='scatter')
    # sensitivity.plot(x='Capacity', y='Avg_Edge_Ctrs', kind='scatter')

    plt.show()
