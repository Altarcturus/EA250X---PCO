import re
import json
import logging
import numpy as np
import pandas as pd

from pathlib import Path
from meta.meta import runtime
from entity.ObfNetwork import ObfNetwork
from entity.Obfuscator import Obfuscator
from typing import Any, Dict, List, Optional, Set, Union
from entity.MeasuringUnits import CapacityMU, CentralityMU, NoiseMU
from entity.ObfScenario import ObfScenario, ScenarioState, ScenarioScore

logger = logging.getLogger('Logger')


class BeamSearch:

    """Beam search algorithm for obfuscation scenarios.

    This class implements a beam search to find optimal obfuscation scenarios
    by exploring topology and noise modifications.

    Attributes:
        _start_scen (ObfScenario): The initial scenario.
        _obfuscator (Obfuscator): The obfuscator instance.
        _cap_mu (CapacityMU): Capacity measuring unit.
        _beam_params (Dict[str, int]): Beam search parameters.
        _base_nodes (Set[str]): Base nodes for topology changes.
        _cache (Dict[str, ScenarioScore]): Cache of evaluated states.
        _kpis (Dict[str, List[Any]]): Key performance indicators.
    """

    _start_scen: ObfScenario
    _obfuscator: Obfuscator
    _cap_mu: CapacityMU
    _beam_params: Dict[str, int]
    _base_nodes: Set[str]
    _cache: Dict[str, ScenarioScore]
    _kpis: Dict[str, List[Any]]

    def __init__(
        self,
        scenario: ObfScenario,
        obfuscator: Obfuscator,
        calculator: CapacityMU,
        params: Dict[str, int],
        base_nodes: Set[str]
    ) -> None:
        """Initialize the BeamSearch instance.

        Args:
            scenario (ObfScenario): The starting scenario.
            obfuscator (Obfuscator): The obfuscator.
            calculator (CapacityMU): Capacity measuring unit.
            params (Dict[str, int]): Beam search parameters.
            base_nodes (Set[str]): Base nodes.
        """

        self._start_scen = scenario
        self._obfuscator = obfuscator
        self._cap_mu = calculator
        self._beam_params = params
        self._base_nodes = base_nodes

        self._cache = self._init_cache()
        self._kpis = {'id': [], 'Score': [], 'Obf_Mag': []}

    @classmethod
    def read_json(cls, filepath: Union[str, Path]) -> "BeamSearch":
        """Create a BeamSearch instance from a JSON configuration file.

        Args:
            filepath (Union[str, Path]): Path to the JSON file.

        Returns:
            BeamSearch: The initialized instance.
        """

        filepath = Path(filepath)

        with open(filepath, 'r') as f:
            # Collect parameters
            params = json.load(f)
            beam_params = params['beam']
            network = ObfNetwork.load(**params['network'])
            noise_params = pd.DataFrame(params['noise'])

            # Choose test buses and nodes
            test_buses = network.select_random_buses(beam_params['test_size'])
            base_nodes = network.get_substation_from_bus(test_buses)
            logger.info(base_nodes)

            # Create observers
            cap_mu = CapacityMU(
                net=network, test_buses=test_buses, **params['cap_load'])
            network.register_observer(cap_mu)

            noise_mu = NoiseMU(network, noise_params)
            network.register_observer(noise_mu)

            ctr_mu = CentralityMU(network, base_nodes)
            network.register_observer(ctr_mu)

            # Create the obfuscator
            obfuscator = Obfuscator(network, cap_mu, ctr_mu, noise_mu)
            obfuscator.create_fake_elts(pd.DataFrame(params['topo']))
            obfuscator.reset_observers()

            # Generate the initial scenario
            start_scen = ObfScenario.from_net(network, noise_params)
            obfuscator.state = start_scen.state

        return cls(start_scen, obfuscator, cap_mu, beam_params, base_nodes)

    @property
    def kpis(self) -> pd.DataFrame:
        """Get the KPIs as a DataFrame.

        Returns:
            pd.DataFrame: The KPIs.
        """
        kpis = self._kpis.copy()
        idxs = kpis.pop('id')
        return pd.DataFrame(kpis, index=idxs)

    def _init_cache(self) -> Dict[str, ScenarioScore]:
        """Initialize the evaluation cache.

        Returns:
            Dict[str, ScenarioScore]: The cache dictionary.
        """
        return {self._start_scen.state.get_key(): self._start_scen.score}

    def evaluate(self, state: ScenarioState) -> ScenarioScore:
        """Evaluate a scenario state.

        Args:
            state (ScenarioState): The state to evaluate.

        Returns:
            ScenarioScore: The score of the state.
        """
        key = state.get_key()
        if key in self._cache:
            return self._cache[key]

        results: Dict[str, float] = {}
        self._obfuscator.state = state

        # Collecting centrality distance
        ctrs_dist = self._obfuscator.apply_state(state_flag='TOPO') or {}
        results |= ctrs_dist

        # Collecting noise statistical distance
        noise_dist = self._obfuscator.apply_state(state_flag='NOISE') or {}
        results |= noise_dist

        results['KPIs_Distance'] = self._beam_params['weight'] * results['Avg_ctrs_dist'] + \
            (1 - self._beam_params['weight']) * results['Avg_noise_dist']

        # Collecting capacity distance
        cap_dist = {'Capacity_Distance': 0.0}
        for i in range(1):
            new_val = self._obfuscator.apply_noise()
            cap_dist['Capacity_Distance'] = (
                1/(i+1)) * (cap_dist['Capacity_Distance'] * i + new_val['Capacity_Distance'])
        results |= cap_dist
        self._obfuscator.remove_state()

        obf_mag = self._obfuscator.get_obf_mag()
        score = ScenarioScore(obf_mag, results)

        self._kpis['id'].append(key)
        self._kpis['Score'].append(score.score)
        self._kpis['Obf_Mag'].append(obf_mag)
        for k, v in results.items():
            try:
                self._kpis[k].append(v)
            except KeyError:
                self._kpis[k] = [v]

        return score

    def neighbours(self, state: ScenarioState, flag: str) -> Set[ScenarioState]:
        """Get neighboring states for a given state.

        Args:
            state (ScenarioState): The current state.
            flag (str): The type of neighbors ('TOPO' or 'NOISE').

        Returns:
            Set[ScenarioState]: The neighboring states.
        """
        self._obfuscator.state = state
        self._obfuscator.apply_state(state_flag='TOPO', results=False)

        if flag == 'TOPO':
            res = self._topo_nbs(state)
        else:
            res = self._noise_nbs(state)

        self._obfuscator.remove_state(topo_only=True)
        return res

    def _topo_nbs(self, state: ScenarioState) -> Set[ScenarioState]:
        """Get topology neighbors.

        Args:
            state (ScenarioState): The current state.

        Returns:
            Set[ScenarioState]: Topology neighboring states.
        """
        neighs = set()

        for _ in range(4):
            t_chosen = self._obfuscator.choose_topo_flips(
                self._base_nodes,
                np.random.randint(1, self._beam_params['topo_max_speed']+1))
            new_top_sel = state.selections

            t_idx = [(k.name, v) for k, values in t_chosen.items()
                     for v in values]
            tmp = new_top_sel.loc[t_idx, 'connected']  # type: ignore
            new_top_sel.loc[t_idx, 'connected'] = ~tmp
            new_top_sel.loc[t_idx, 'noisy'] = False

            new_state = ScenarioState(new_top_sel, state.noise_params)
            neighs.add(new_state)

        return neighs

    def _noise_nbs(self, state: ScenarioState) -> Set[ScenarioState]:
        """Get noisy neighbors.

        Args:
            state (ScenarioState): The current state.

        Returns:
            Set[ScenarioState]: Noisy neighboring states.
        """
        neighs = set()

        n_chosen = self._obfuscator.choose_noise_flips(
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
        np_up.avg_pct *= 1.05

        np_down = state.noise_params
        np_down.avg_pct *= 0.95

        neighs.add(ScenarioState(state.selections, np_up))
        neighs.add(ScenarioState(state.selections, np_down))

        return neighs

    @runtime
    def search(self, *, tdepth: Optional[int] = None, twidth: Optional[int] = None, ndepth: Optional[int] = None, nwidth: Optional[int] = None) -> ObfScenario:
        """Perform the search to get the best obfuscation scenario.
        The search is done in two steps, first through topology modifications, and then by applying noise.

        Args:
            tdepth (Optional[int]): depth of the topology search
            twidth (Optional[int]): width of the topology search
            ndepth (Optional[int]): depth of the noise search
            nwidth (Optional[int]): width of the noise search

        Returns:
            ObfScenario: the best scenario found by the search
        """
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
                        score = self.evaluate(nb)
                        candidates.append(ObfScenario(nb, score))

                candidates.sort(key=lambda x: x.score, reverse=True)
                beam = [c for c in candidates[:width]]
                if beam[0].score > best.score:
                    best = beam[0]
            return best

        logger.info("Searching ...")
        best_topo = find_best(
            self._start_scen, beam_tdepth, beam_twidth, 'TOPO')
        best_scen = find_best(
            best_topo, beam_ndepth, beam_nwidth, 'NOISE')
        logger.info('Search completed.')

        self._obfuscator.state = best_scen.state
        self._obfuscator.apply_state(state_flag='TOPO', results=False)
        self._obfuscator.save_current_net("data/results/best_scen")

        return best_scen

    def save(self, root: Union[str, Path], scenario: ObfScenario) -> None:
        """Save the given scenario to a folder.

        Args:
            root (Union[str, Path]): the folder containing the scenario
            scenario (ObfScenario): the scenario to save
        """

        root = Path(root)

        # Find existing sim_* folders and extract their numbers
        pattern = re.compile(r"^sim_(\d+)$")
        nums = []
        for p in root.iterdir():
            if p.is_dir():
                m = pattern.match(p.name)
                if m:
                    nums.append(int(m.group(1)))

        next_i = (max(nums) + 1) if nums else 1   # if none exist, start at 1
        new_folder = root / f"sim_{next_i}"
        new_folder.mkdir()

        scenario.to_json(new_folder)
        self.kpis.to_csv(f"{new_folder}/kpis.csv", index_label='id')
        logger.info(f"Scenario saved. Key: {scenario.state.get_key()}")


if __name__ == '__main__':
    logger.setLevel('INFO')
    searcher = BeamSearch.read_json('data/params/search_params_1.json')
    print('Initialized')
    ScenarioScore.set_coeff(2.5)
    res = searcher.search()
    print(res.score)
    print(searcher.kpis)
