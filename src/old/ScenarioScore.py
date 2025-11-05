from SimUtils import minkowski_rel
from ScenarioState import ScenarioState


class ScenarioScore:

    distance: float
    obf_prop: float
    noise_mag: float

    def __init__(self, distance: float, obf_prop: float, noise_mag: float):
        self.distance = distance
        self.obf_prop = obf_prop
        self.noise_mag = noise_mag/100

    def __str__(self) -> str:
        res = "Values:\n"
        res += f" - distance: {self.distance:.3f}\n"
        res += f" - obf_prop: {self.obf_prop:.3f}\n"
        res += f" - noise_mag: {self.noise_mag:.3f}\n"
        res += f"Score: {self.score:.3f}"
        return res

    @property
    def score(self) -> float:
        return self.obf_prop + self.noise_mag - self.distance


class ScoreCalculator:
    def __init__(self, base_state: ScenarioState) -> None:
        self.base = base_state

    def calculate(self, state: ScenarioState, distances: list[float]) -> float:
        topo_dist = minkowski_rel(
            self.base.selections['connected'], state.selections['connected'])
        noise_dist = minkowski_rel(
            self.base.selections['noisy'], state.selections['noisy'])
        cap_dist = sum(distances)/len(distances)
        return topo_dist + noise_dist - cap_dist
