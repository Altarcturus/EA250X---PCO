from typing import Any, Dict, List
from copy import deepcopy
import pandas as pd
import numpy as np
import pypowsybl.network as nw

from CapacityCalculator import CapacityCalculator
from ScenarioState import ScenarioState
from Obfuscator import Obfucsator
from SimData import SimData
from SimUtils import load_network


class BeamSearcher:
    def __init__(self, net: nw.Network) -> None:

        self.net = net
        self.obfuscator = Obfucsator(net)
        self.calculator = CapacityCalculator(0.3, 0.1)
        self.beam_width = 8
        self.cache: Dict[str, float] = {}

    def evaluate(self, state: ScenarioState) -> float:
        key = state.get_key()
        if key in self.cache:
            return self.cache[key]

        self.obfuscator.apply_state(state)
        results = []
        for i in range(10):
            obf_net = self.obfuscator.apply_noise()
            results.append(self.calculator.analyse(obf_net))
        self.obfuscator.remove_state()

        res_df = pd.DataFrame(results)
        distance = np.sqrt(sum(x**2 for x in res_df.mean()))
        self.cache[key] = distance
        return distance

    def neighbours(self, state: ScenarioState) -> list[ScenarioState]:
        # Currently, there are 4 new neighbours every time
        neighs = []
        # flip one topo element
        flip_tc = state.topo_choices.copy()
        flip_topo_elt: str = np.random.choice(flip_tc.index)

        flip_tc.loc[flip_topo_elt] = not flip_tc.loc[flip_topo_elt]
        print(
            f"Flipping {flip_topo_elt} from {not flip_tc.loc[flip_topo_elt]} to {flip_tc.loc[flip_topo_elt]}")

        new_state = ScenarioState(flip_tc,
                                  state.noise_choices.copy(),
                                  state.noise_params.copy())
        new_state.align_noise_to_topo()
        neighs.append(new_state)

        # flip one noise element
        flip_nc = state.noise_choices.copy()
        flip_noise_elt: str = np.random.choice(flip_nc.index)
        print(f"Flipping {flip_noise_elt}")
        flip_nc.loc[flip_topo_elt] = not flip_nc.loc[flip_noise_elt]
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
                                    state.topo_choices.copy(),
                                    np_up))
        neighs.append(ScenarioState(state.topo_choices.copy(),
                                    state.topo_choices.copy(),
                                    np_down))
        return neighs

    def search(self, depth, param_folder):

        def _read_params(folder) -> ScenarioState:
            self.obfuscator.create_fakes(folder)
            return ScenarioState.from_json("data/scenario_state.json")

        start_state = _read_params(param_folder)

        beam = [(start_state, self.evaluate(start_state))]
        best = beam[0]

        for _ in range(depth):
            print("New depth level")
            candidates: list[tuple[ScenarioState, float]] = []
            for state, _ in beam:
                for nb in self.neighbours(state):
                    print(f"New neighbour: {nb}")
                    score = self.evaluate(nb)
                    candidates.append((nb, score))

            candidates.sort(key=lambda x: x[1])
            beam = [c for c in candidates[:self.beam_width]]
            print(beam)
            if beam[0][1] < best[1]:
                best = beam[0]
                best[0].to_json()
                print("Saving the network!")
        return best


if __name__ == '__main__':
    net = load_network('data/CIGRE_LV.zip', 'CIGRE')
    searcher = BeamSearcher(net)
    res = searcher.search(2, "data/params")
    print(res)
