import time
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import log_config

from pathlib import Path
from SimUtils import minkowski
from Network import ObfNetwork
from Obfuscator import Obfuscator
from FakesGenerator import FakesGenerator
from NetworkAnalyser import NetworkAnalyser
from typing import Any, Dict, List, Optional, Union, Set, Tuple
from CapacityCalculator import CapacityCalculator
from ScenarioState import ScenarioState, ScenarioScore, ObfScenario


logger = logging.getLogger('Logger')


class BeamSearcher:
    def __init__(
            self,
            analyser: NetworkAnalyser,
            obfuscator: Obfuscator,
            calculator: CapacityCalculator,
            start_state: ScenarioState,
            beam_params: Dict[str, int]):

        self._obfuscator = obfuscator
        self._calculator = calculator
        self._start_state = start_state
        self._analyser = analyser
        self._beam_params = beam_params
        self._start_score = ScenarioScore(0.0, 0.0, 0.0, 0.0, 0.0)
        self._cache = self._init_cache()
        self._sensitivity = pd.DataFrame(
            columns=['Capacity', 'Topo_Dist', 'Score', 'Noise'], index=pd.Index([], dtype=str))

    @classmethod
    def read_json(cls, filepath: Union[str, Path]) -> "BeamSearcher":
        filepath = Path(filepath)

        with open(filepath, 'r') as f:
            params = json.load(f)
            beam_params = params['beam']
            net = ObfNetwork.load(**params['network'])

            test_buses = net.select_random_buses(
                params['cap_load']['nb_tests'])
            cap_calc = CapacityCalculator(
                net=net.net, test_buses=test_buses, **params['cap_load'])

            analyser = NetworkAnalyser(
                net, net.get_substation_from_bus(test_buses))
            obfuscator = Obfuscator(net)

            topo_params = pd.DataFrame(params['topo'])
            fgenerator = FakesGenerator(net, analyser, topo_params)
            fgenerator.create_fake_elts()

            noise_params = pd.DataFrame(params['noise'])
            start_state = ScenarioState.from_net(net, noise_params)

        return cls(analyser, obfuscator, cap_calc, start_state, beam_params)

    def _init_cache(self) -> Dict[str, ScenarioScore]:
        return {self._start_state.get_key(): self._start_score}

    def evaluate(self, state: ScenarioState) -> ScenarioScore:
        key = state.get_key()
        if key in self._cache:
            return self._cache[key]

        distances = []
        self._obfuscator.state = state
        self._obfuscator.apply_state(state_flag='TOPO')
        node_distances = self._analyser.calc_ctrs_dist()
        self._obfuscator.apply_state(state_flag='NOISE')
        # self.obfuscator.apply_state()
        for _ in range(10):
            obf_net = self._obfuscator.apply_noise()
            dist = self._calculator.analyse(obf_net.net)
            distances.append(dist)
        self._obfuscator.remove_state()

        topo_dist = minkowski(
            self._start_state.selections['connected'], state.selections['connected'], p=1)

        # btw_edge_ctrs_dist = graph.distance(
        #     'EDGE', 'CF_Betweenness', test_buses, self.start_graph)
        # lap_edge_ctrs_dist = graph.distance(
        #     'EDGE', 'Laplacian', test_buses, self.start_graph)
        # avg_edge_ctrs_dist = graph.distance(
        #     'EDGE', 'mean', test_buses, self.start_graph)

        noise_dist = sum(state.selections['noisy'])/len(state.selections)
        noise_mag = state.noise_params.avg_pct.mean()/100
        cap_dist = sum(distances)/len(distances)

        score = ScenarioScore(topo_dist, 0.0,
                              noise_dist, noise_mag, cap_dist)
        self._cache[key] = score
        logger.debug(score)

        self._sensitivity.loc[key] = {
            'Capacity': cap_dist,
            'Topo_Dist': topo_dist,
            'Noise': 10*noise_dist*noise_mag,
            'Score': max(0, score.score)
        }
        self._sensitivity.loc[key, list(node_distances.keys())] = list(
            node_distances.values())
        self._sensitivity.loc[key, 'Avg_Ctrs_Dist'] = np.mean(
            list(node_distances.values()))

        return score

    def neighbours(self, state: ScenarioState) -> Set[ScenarioState]:
        # Currently, there are 4 new neighbours every time -> beam_width

        neighs = set()
        for _ in range(1):
            self._obfuscator.state = state
            self._obfuscator.apply_state(state_flag='TOPO')
            t_chosen = self._analyser.choose_topo_flips(
                np.random.randint(1, self._beam_params['topo_max_speed']+1))
            n_chosen = self._analyser.choose_noise_flips(
                np.random.randint(1, self._beam_params['noise_max_speed']+1))
            self._obfuscator.remove_state(topo_only=True)

            new_top_sel = state.selections
            t_idx = [(k.name, v) for k, values in t_chosen.items()
                     for v in values]
            tmp = new_top_sel.loc[t_idx, 'connected']  # type: ignore
            new_top_sel.loc[t_idx, 'connected'] = ~tmp
            new_top_sel.loc[t_idx, 'noisy'] = False
            new_state = ScenarioState(new_top_sel, state.noise_params)
            neighs.add(new_state)

            new_val_sel = state.selections
            n_idx = [(k.name, v) for k, values in n_chosen.items()
                     for v in values]
            tmp = new_val_sel.loc[n_idx, 'noisy']  # type: ignore
            new_val_sel.loc[n_idx, 'noisy'] = ~tmp
            new_state = ScenarioState(new_val_sel, state.noise_params)
            neighs.add(new_state)

            # Modify the noise magnitude slightly
            np_up = state.noise_params
            np_up.avg_pct *= 1.1
            np_down = state.noise_params
            np_down.avg_pct *= 0.9
            neighs.add(ScenarioState(state.selections, np_up))
            neighs.add(ScenarioState(state.selections, np_down))

        return neighs

    def search(self, depth: Optional[int] = None, width: Optional[int] = None) -> Tuple[ScenarioState, ScenarioScore]:

        beam = [(self._start_state, self._start_score)]
        best = beam[0]
        beam_depth = self._beam_params['dft_depth'] if depth is None else depth
        beam_width = self._beam_params['dft_width'] if width is None else width

        logger.info("Searching ...")
        for level in range(beam_depth):
            logger.info(f"Depth level {level}")
            candidates: List[Tuple[ScenarioState, ScenarioScore]] = []
            for state, _ in beam:
                for nb in self.neighbours(state):
                    score = self.evaluate(nb)
                    candidates.append((nb, score))

            candidates.sort(key=lambda x: x[1].score, reverse=True)
            # rd.shuffle(candidates)
            beam = [c for c in candidates[:beam_width]]
            if beam[0][1] > best[1]:
                # logger.info(f"New best: {best[1]}")
                best = beam[0]
                best[0].to_json()

        return best


def runtime(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        res = func(*args, **kwargs)
        end = time.time()
        with open("data/runtime.log", 'a') as f:
            current = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            minutes = int((end - start) // 60)
            seconds = int((end - start) % 60)
            f.write(
                f"{current}: {func.__name__} performed in {minutes:02d} min {seconds:02d} s.\n")
        return res
    return wrapper


class BeamSearch:
    def __init__(self,
                 scenario: ObfScenario,
                 analyser: NetworkAnalyser,
                 obfuscator: Obfuscator,
                 calculator: CapacityCalculator,
                 params) -> None:

        self._start_scen = scenario
        self._analyser = analyser
        self._obfuscator = obfuscator
        self._calculator = calculator
        self._beam_params = params

        self._cache = self._init_cache()
        self._sensitivity = pd.DataFrame(
            columns=['Capacity', 'Topo_Dist', 'Score', 'Noise'], index=pd.Index([], dtype=str))

    @classmethod
    def read_json(cls, filepath: Union[str, Path]) -> "BeamSearch":
        filepath = Path(filepath)

        with open(filepath, 'r') as f:
            params = json.load(f)
            beam_params = params['beam']
            net = ObfNetwork.load(**params['network'])

            test_buses = net.select_random_buses(
                params['cap_load']['nb_tests'])
            cap_calc = CapacityCalculator(
                net=net.net, test_buses=test_buses, **params['cap_load'])

            analyser = NetworkAnalyser(
                net, net.get_substation_from_bus(test_buses))
            obfuscator = Obfuscator(net)

            topo_params = pd.DataFrame(params['topo'])
            fgenerator = FakesGenerator(net, analyser, topo_params)
            fgenerator.create_fake_elts()

            noise_params = pd.DataFrame(params['noise'])
            start_scen = ObfScenario.from_net(net, noise_params)

        return cls(start_scen, analyser, obfuscator, cap_calc, beam_params)

    def _init_cache(self) -> Dict[str, ScenarioScore]:
        return {self._start_scen.state.get_key(): self._start_scen.score}

    def evaluate(self, state, flag='TOPO'):
        key = state.get_key()
        if key in self._cache:
            return self._cache[key]

        distances = []
        self._obfuscator.state = state
        self._obfuscator.apply_state(state_flag='TOPO')
        node_distances = self._analyser.calc_ctrs_dist()
        self._obfuscator.apply_state(state_flag='NOISE')
        for _ in range(10):
            obf_net = self._obfuscator.apply_noise()
            dist = self._calculator.analyse(obf_net.net)
            distances.append(dist)
        self._obfuscator.remove_state()

        topo_dist = minkowski(
            self._start_scen.state.selections['connected'], state.selections['connected'], p=1)

        noise_dist = sum(state.selections['noisy'])/len(state.selections)
        noise_mag = state.noise_params.avg_pct.mean()/100
        cap_dist = sum(distances)/len(distances)

        score = ScenarioScore(topo_dist, float(np.mean(list(node_distances.values()))),
                              noise_dist, noise_mag, cap_dist)
        self._cache[key] = score
        logger.debug(score)

        if flag == 'TOPO':
            self._sensitivity.loc[key] = {
                'Capacity': cap_dist,
                'Topo_Dist': topo_dist,
                'Noise': 10*noise_dist*noise_mag,
                'Score': max(0, score.score)
            }
            self._sensitivity.loc[key, list(node_distances.keys())] = list(
                node_distances.values())
            self._sensitivity.loc[key, 'Avg_Ctrs_Dist'] = np.mean(
                list(node_distances.values()))

        return score

    def neighbours(self, state, flag='TOPO'):
        neighs = set()
        self._obfuscator.state = state

        if flag == 'TOPO':
            for _ in range(3):
                self._obfuscator.apply_state(state_flag='TOPO')
                t_chosen = self._analyser.choose_topo_flips(
                    np.random.randint(1, self._beam_params['topo_max_speed']+1))

                new_top_sel = state.selections
                t_idx = [(k.name, v) for k, values in t_chosen.items()
                         for v in values]
                tmp = new_top_sel.loc[t_idx, 'connected']  # type: ignore
                new_top_sel.loc[t_idx, 'connected'] = ~tmp
                new_top_sel.loc[t_idx, 'noisy'] = False
                new_state = ScenarioState(new_top_sel, state.noise_params)
                neighs.add(new_state)

        elif flag == 'NOISE':
            self._obfuscator.apply_state(state_flag='TOPO')
            n_chosen = self._analyser.choose_noise_flips(
                np.random.randint(1, self._beam_params['noise_max_speed']+1))
            new_val_sel = state.selections
            n_idx = [(k.name, v) for k, values in n_chosen.items()
                     for v in values]
            tmp = new_val_sel.loc[n_idx, 'noisy']  # type: ignore
            new_val_sel.loc[n_idx, 'noisy'] = ~tmp
            new_state = ScenarioState(new_val_sel, state.noise_params)
            neighs.add(new_state)

            # Modify the noise magnitude slightly
            np_up = state.noise_params
            np_up.avg_pct *= 1.1
            np_down = state.noise_params
            np_down.avg_pct *= 0.9
            neighs.add(ScenarioState(state.selections, np_up))
            neighs.add(ScenarioState(state.selections, np_down))

        self._obfuscator.remove_state(topo_only=True)
        return neighs

    @runtime
    def search(self, tdepth: Optional[int] = None, twidth: Optional[int] = None, ndepth: Optional[int] = None, nwidth: Optional[int] = None) -> ObfScenario:
        beam_tdepth = self._beam_params['dft_tdepth'] if tdepth is None else tdepth
        beam_twidth = self._beam_params['dft_twidth'] if twidth is None else twidth
        beam_ndepth = self._beam_params['dft_ndepth'] if ndepth is None else ndepth
        beam_nwidth = self._beam_params['dft_nwidth'] if nwidth is None else nwidth

        def find_best(start_scen: ObfScenario, depth: int, width: int, flag: str) -> ObfScenario:
            beam = [start_scen]
            best = beam[0]
            for level in range(depth):
                logger.info(f"Depth level {level}")
                candidates: List[ObfScenario] = []
                for scenario in beam:
                    for nb in self.neighbours(scenario.state, flag):
                        score = self.evaluate(nb, flag)
                        candidates.append(ObfScenario(nb, score))

                candidates.sort(key=lambda x: x.score, reverse=True)
                beam = [c for c in candidates[:width]]
                if beam[0].score > best.score:
                    best = beam[0]
            return best

        logger.info("Searching ...")
        best_topo = find_best(
            self._start_scen, beam_tdepth, beam_twidth, 'TOPO')
        # best_scen = find_best(
        #     best_topo, beam_ndepth, beam_nwidth, 'NOISE')

        print("Search done. Saving results")
        return best_topo

    def save(self, folder: Union[str, Path], scenario: ObfScenario):
        folder = Path(folder)
        scenario.to_json(folder)
        self._sensitivity.to_csv(
            f"{folder}/sensitivity.csv")


if __name__ == '__main__':
    # logger.setLevel('INFO')
    # net = load_network('data/CIGRE_LV_3.zip', 'CIGRE')
    # searcher = BeamSearcher(net, "data/params")
    # res = searcher.search(depth=4)
    # print(res[0])
    # print(res[1])

    # searcher = BeamSearch_2.read_json('data/params/search_params_2.json')
    # res = searcher.search()
    # sensitivity = searcher._sensitivity
    # print(res.state)
    # print(res.score)
    # searcher._obfuscator.state = res.state
    # searcher._obfuscator.apply_state(state_flag='TOPO')
    # print(searcher._analyser._base_nodes)
    # print(res[2])
    # print(searcher.sensitivity)

    # ['Capacity', 'CF_Betweenness', 'TV_Closeness', 'CF_Closeness', 'Laplacian', 'Avg_Ctrs', 'CF_Edge_Betweenness', 'Edge_Laplacian', 'Avg_Edge_Ctrs']
    # NCF_Betweenness_Z,NCF_Betweenness,NSP_Betweenness,NCF_Closeness,NSP_Closeness,NTV_Closeness,NCF_Laplacian,NNX_Laplacian
    sensitivity = pd.read_csv(
        'data/results/sim_no_noise_sensi/sensitivity.csv', index_col='id')
    # sensitivity.to_csv('data/new_sensitivity2.csv', mode='w', header=True)
    print(sensitivity)
    sensitivity['Capacity'] *= 100
    sensitivity.plot(x='Capacity', y='Avg_Ctrs_Dist',
                     kind='scatter', s='Score')
    plt.xlim(0, 55)
    # sensitivity.plot(x='Capacity', y='Avg_Ctrs', kind='scatter', s='Score')
    # plt.xlim(0, 55)
    plt.show()

    sensitivity['Ctrs_Cat'] = np.floor(
        sensitivity['NNX_Laplacian']*1000)/1000

    maxs = []
    for _, data in sensitivity.groupby('Ctrs_Cat'):
        maxs.append(data.max().Capacity)
    plt.plot(range(0, len(maxs)), maxs)
    plt.show()

    avgs = []
    for _, data in sensitivity.groupby('Ctrs_Cat'):
        avgs.append(data.mean().Capacity)
    plt.plot(range(0, len(avgs)), avgs)
    # sensitivity = pd.read_csv('data/sensitivity7.csv')
    # sensitivity.to_csv('data/sensitivity7.csv', mode='w', header=True)
    # sensitivity.plot(x='Capacity', y='Avg_Ctrs', kind='scatter')
    # sensitivity.plot(x='Capacity', y='Avg_Edge_Ctrs', kind='scatter')

    plt.show()
