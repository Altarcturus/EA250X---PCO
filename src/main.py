import time
import argparse

from SimData import SimData
from SimUtils import load_network
from ScenarioAnalyser import ScenarioAnalyser
from TopologyObfuscator import TopologyObfuscator
from ResultsAnalyser import ResultsAnalyser

def save_obf_results(top_obf: TopologyObfuscator, analyser: ScenarioAnalyser) -> None:
    top_obf.save_obf_params()
    #analyser.save_results()


def print_runtimes(runtimes: dict[str, float]) -> None:
    res = 'Runtimes: \n'
    for k, v in runtimes.items():
        res += f' - {k}: {v} s\n'
    print(res)


def main():
    args = parser.parse_args()
    runtimes = {}
    start = time.time()
    net = load_network('data/CIGRE_LV.zip', 'CIGRE')
    sim_data = SimData(net)
    analyser = ScenarioAnalyser(sim_data, args.cap[0], args.cap[1])
    top_obf = TopologyObfuscator(sim_data)
    analyser.calculate_capacity()
    top_obf.obfuscate(
        analyser, args.simloops[0], args.simloops[1], args.simloops[2])
    obf_time = time.time()
    runtimes['Obfuscation'] = obf_time - start
    #save_obf_results(top_obf, analyser)

    save_time = time.time()
    runtimes['Saving results'] = save_time - obf_time
    print_runtimes(runtimes)
    res_analyser = ResultsAnalyser(sim_data)
    print(sim_data.cap_results)
    print(sim_data.tweaks)
    print(res_analyser.distances)


parser = argparse.ArgumentParser()
parser.add_argument(
    '--cap', nargs=2, help='A tuple containing p and q for the tested capacity', type=float)
parser.add_argument('--simloops', nargs=3,
                    help='Number of topologies, noise an iterations', type=int)
main()
