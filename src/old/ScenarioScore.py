from SimUtils import minkowski_rel
from ScenarioState import ScenarioState
from functools import total_ordering


@total_ordering
class ScenarioScore:
    def __init__(self, topo_dist: float, noise_dist: float, noise_mag: float, cap_dist: float):
        self.topo_dist = topo_dist
        self.noise_dist = noise_dist
        self.noise_mag = noise_mag
        self.cap_dist = cap_dist

    def __str__(self) -> str:
        res = "Values:\n"
        res += f" - distance: {self.cap_dist:.3f}\n"
        res += f" - obf_topo: {self.topo_dist:.3f}\n"
        res += f" - obf_noise: {self.noise_dist:.3f}\n"
        res += f" - noise_mag: {self.noise_mag:.3f}\n"
        res += f"Score: {self.score:.3f}"
        return res

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score == other.score

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ScenarioScore):
            return NotImplemented
        return self.score < other.score

    @property
    def score(self) -> float:
        return self.topo_dist + self.noise_dist + self.noise_mag - self.cap_dist


# class ScoreCalculator:
#     def __init__(self, base_state: ScenarioState) -> None:
#         self.base = base_state

#     def calculate(self, state: ScenarioState, distances: list[float]) -> ScenarioScore:
#         topo_dist = minkowski_rel(
#             self.base.selections['connected'], state.selections['connected'], p=1)
#         noise_dist = sum(state.selections['noisy'])/len(state.selections)
#         noise_mag = state.noise_params.avg_pct.mean()/100
#         cap_dist = sum(distances)/len(distances)
#         return ScenarioScore(topo_dist, noise_dist, noise_mag, cap_dist)
