import os
import numpy as np
import warnings as wn
import pandapower as pp

# from copy import deepcopy
from utils import read_cim
# from entity.ResDisplay import ResDisplay
from entity.ParamParser import ParamParser
from entity.ObfSimulator import ObfSimulator
# from entity.NetTransformer import NetTransformer
# from pandapower.auxiliary import LoadflowNotConverged


def main():
    wn.filterwarnings("ignore", category=FutureWarning)

    # Creating the net
    folder = os.path.join(os.getcwd(), 'data/example_cim')
    init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                                 'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])
    pp.runpp(init_net)

    # Reading the parameter file
    parser = ParamParser('data/meta/metadata.json')
    params_table = parser.parse('data/params/Laplace_increase.csv')

    # Running the simulation
    simulator = ObfSimulator(init_net, params_table, 1)
    simulator.simulate()
    simulator.plot()


if __name__ == "__main__":
    main()
