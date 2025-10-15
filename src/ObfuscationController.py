import time
import pypowsybl.network as nw

from SimUtils import SimUtils
from ScenarioAnalyser import ScenarioAnalyser
from TopologyObfuscator import TopologyObfuscator

# TODO - Create a class to manage the simulation entirely : Obfuscation + Best result selection


class ObfSimulator:
    def __init__(self, filepath: str) -> None:
        self.net = self.load_network(filepath)

    def load_network(self, filepath: str) -> nw.Network:
        match filepath.split('.')[-1]:
            case 'xlsx':
                return SimUtils.create_cigre_lv(filepath)
            case 'zip':
                return SimUtils.create_cigre_lv(filepath)
            case _:
                return nw.create_empty()

    def save_obf_results(self, top_obf: TopologyObfuscator, analyser: ScenarioAnalyser) -> None:
        top_obf.save_obf_params()
        analyser.save_results()

    def print_runtimes(self, runtimes: dict[str, float]) -> None:
        res = 'Runtimes: \n'
        for k, v in runtimes.items():
            res += f' - {k}: {v} s\n'
        print(res)

    def run_obfuscation(self, cap_p: float, cap_q: float, n_topo: int, n_noise: int) -> None:
        runtimes = {}
        start = time.time()
        analyser = ScenarioAnalyser(self.net, cap_p, cap_q)
        top_obf = TopologyObfuscator(self.net, analyser)
        analyser.calculate_capacity()
        top_obf.obfuscate(n_topo, n_noise)
        obf_time = time.time()
        runtimes['Obfuscation'] = obf_time - start
        self.save_obf_results(top_obf, analyser)
        save_time = time.time()
        runtimes['Saving results'] = save_time - obf_time
        self.print_runtimes(runtimes)


if __name__ == '__main__':
    obf_controller = ObfSimulator('data/CIGRE_LV.zip')
    obf_controller.run_obfuscation(0.3, 0.1, 10, 10)
