class ScenarioScore:

    distance: float
    obf_prop: float
    noise_mag: float

    def __init__(self, distance: float, obf_prop: float, noise_mag: float):
        self.distance = distance
        self.obf_prop = obf_prop
        self.noise_mag = noise_mag

    def __str__(self) -> str:
        res = "Values:\n"
        res += f" - distance: {self.distance}\n"
        res += f" - obf_prop: {self.obf_prop}\n"
        res += f" - noise_mag: {self.noise_mag}\n"
        res += f"Score: {self.score}"
        return res

    @property
    def score(self) -> float:
        return self.obf_prop + self.noise_mag - self.distance
