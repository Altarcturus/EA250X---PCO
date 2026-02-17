import meta.meta as meta
import logging
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

from control.BeamSearch import BeamSearch
from ui.SimulationDisplay import SimulationDisplay
from entity.ObfScenario import ObfScenario, ScenarioScore
from entity.ObfNetwork import ObfNetwork
from entity.Obfuscator import Obfuscator

plt.rcParams.update({'font.size': 16})


def main(*args, **kwargs):
    """
    Main entry point for the application.

    This function initializes the logger, sets up the beam search, runs the search,
    saves results, and optionally displays scenarios.

    Args:
        *args: Variable length argument list.
        **kwargs: Arbitrary keyword arguments.
    """
    logger = logging.getLogger('Logger')
    logger.setLevel('INFO')
    for s in range(1):
        # searcher = BeamSearch.read_json(
        #     f"data/params/search_params_{1}.json")
        # print('Initialized')
        # ScenarioScore.set_coeff(3.5)
        # print(ScenarioScore.get_coeff())
        # res = searcher.search()
        # searcher.save(f"data/simulations", res)
        # print(res.score)
        # print(searcher.kpis)
        # scenario = ObfScenario.from_json(
        #     'data/sim_1/e5e418e3dc17f1953dfefdc59379397e32658eeb1c82279fce823614e7e280ed.json')
        # print(scenario.state)
        # print(scenario.score)
        # kpis = pd.read_csv('data/sim_test/kpis.csv')
        # searcher.display_kpis(kpis)
        # print(kpis)

        folder = f"data/simulations/sim_{231}"
        disp = SimulationDisplay()
        # disp.display_scenario(folder)
        # disp.display_evo(folder, 'Score')
        # disp.display_col(folder, 'Score')
        # disp.display_kpis(folder)
        # disp.test_display(folder)
        disp.display_cat(folder, 'KPIs_Distance')
        disp.display_score_cat(folder)

        # graph = nx.read_gexf('data/results/best_scen/graph.xml')
        # nx.draw(graph, with_labels=True)
        # # nx.draw(searcher._obfuscator.net.active_graph, with_labels=True)
        # plt.show()


main()
