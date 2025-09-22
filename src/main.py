import os
import warnings as wn

from utils import read_cim
from entity.ParamParser import ParamParser
from entity.ObfSimulator import ObfSimulator


def main():
    wn.filterwarnings("ignore", category=FutureWarning)

    # Creating the net
    folder = os.path.join(os.getcwd(), 'data/example_cim')
    init_net = read_cim(folder, run_lf=True)

    # Reading the parameter file
    parser = ParamParser('data/meta/metadata_v2.json')
    params_table = parser.parse('data/params/Laplace_increase.csv')

    # Running the simulation
    simulator = ObfSimulator(init_net, params_table, 200)
    simulator.simulate()
    simulator.plot()


if __name__ == "__main__":
    main()
