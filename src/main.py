import os
import warnings as wn
import pandapower as pp
import pandapower.networks as pn

from utils import read_cim
from entity.ParamParser import ParamParser
from entity.ObfSimulator import ObfSimulator


def main():
    wn.filterwarnings("ignore", category=FutureWarning)

    # Creating the net
    # folder = os.path.join(os.getcwd(), 'data/example_cim')
    # init_net = read_cim(folder, run_lf=True)
    init_net = pn.create_cigre_network_lv()
    pp.runpp(init_net)
    print(init_net.res_gen)
    print(init_net.res_line)
    # Reading the parameter file
    # parser = ParamParser('data/meta/metadata_v2.json')
    # params_table = parser.parse('data/params/Laplace_increase_lines.csv')

    # # Running the simulation
    # simulator = ObfSimulator(init_net, params_table, 100)
    # simulator.simulate()
    # simulator.plot()
    # simulator.plot(1)
    # simulator.plot(0)


if __name__ == "__main__":
    main()
