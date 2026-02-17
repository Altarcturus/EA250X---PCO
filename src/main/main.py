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

    # First Usage: Run simulations to obfuscate the network using the given parameters file
    # for s in range(1):
    # searcher = BeamSearch.read_json(
    #     f"data/params/search_params_{1}.json")
    # logger.info('Initialized')
    # ScenarioScore.set_coeff(3.5)
    # print(ScenarioScore.get_coeff())
    # res = searcher.search()
    # searcher.save(f"data/simulations", res)
    # logger.info(res.score)
    # logger.info(searcher.kpis)

    # Second Usage: Display the results from the given simulation folder
    folder = f"data/simulations/sim_231"
    disp = SimulationDisplay()
    disp.display_scenario(folder)
    disp.display_evo(folder, 'Score')
    disp.display_col(folder, 'Score')
    # disp.display_kpis(folder)
    disp.display_cat(folder, 'KPIs_Distance')
    disp.display_score_cat(folder)


main()
