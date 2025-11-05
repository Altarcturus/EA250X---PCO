from typing import Any, Dict, List, Optional
from copy import deepcopy
import pandas as pd
import numpy as np
import random as rd
import pypowsybl.network as nw

from CapacityCalculator import CapacityCalculator
from old.ScenarioState import ScenarioState
from old.Obfuscator import Obfucsator
from SimData import SimData
from old.ScenarioScore import ScenarioScore
from SimUtils import load_network, minkowski_rel
from RuntimeTracker import RuntimeTracker

MAX_DISTANCE = 0.2


class BeamSearcher:
    def __init__(self, net: nw.Network) -> None:

        self.net = net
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

        def _flip_elts(choices: pd.Series, nb_flips: Optional[int] = 1):
            flips = np.random.choice(
                choices.index, size=nb_flips, replace=False)
            choices.loc[flips] = ~choices.loc[flips]
            return choices

        # flip one topo element
        flip_tc = _flip_elts(state.topo_choices.copy(),
                             nb_flips=rd.randint(2, 7))
        new_state = ScenarioState(flip_tc,
                                  state.noise_choices.copy(),
                                  state.noise_params.copy())
        new_state.align_noise_to_topo()
        neighs.append(new_state)

        # flip one noise element
        flip_nc = _flip_elts(state.noise_choices.copy(),
                             nb_flips=rd.randint(2, 7))
        new_state = ScenarioState(state.topo_choices.copy(),
                                  flip_nc,
                                  state.noise_params.copy())
        new_state.align_noise_to_topo()
        neighs.append(new_state)

        # Modify the noise magnitude slightly
        np_up = state.noise_params.copy()
        np_up.avg_pct *= 1.1
        np_down = state.noise_params.copy()
        np_down.avg_pct *= 0.9
        neighs.append(ScenarioState(state.topo_choices.copy(),
                                    state.noise_choices.copy(),
                                    np_up))
        neighs.append(ScenarioState(state.topo_choices.copy(),
                                    state.noise_choices.copy(),
                                    np_down))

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
