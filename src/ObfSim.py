import pandas as pd

import pypowsybl as pp

from copy import deepcopy
from TopObf import TopologyObfuscator
from ValObf import ValueObfuscator
from DistanceComputer import DistanceComputer


class ObfuscationSimulator:
    def __init__(self, net: pp.network.Network, nb_scen: tuple[int, int]) -> None:
        self.net = net
        self.dc = DistanceComputer()
        self.topo_obf = TopologyObfuscator(self.net)
        self.value_obf = ValueObfuscator(self.dc)
        self.nb_scen_topo = nb_scen[0]
        self.nb_scen_value = nb_scen[1]

    # TO DO : topology modifications can't work with variants, thus copying the net for topo obf and use variants for value obf

    def simulate(self):
        self.topo_obf.fill_scores()
        for t_scen in range(self.nb_scen_topo):
            topo_scen_id = f'Obf_T{t_scen:03d}'
            modif_net = self.topo_obf.obfuscate(nb_elts=1)
            # Moved to the topological copy
            for v_scen in range(self.nb_scen_value):
                value_scen_id = topo_scen_id + f'_N{v_scen:03d}'
                self.value_obf.fill_params(value_scen_id)
                self.value_obf.apply_laplace_noise(
                    modif_net, value_scen_id, 10)
                # Returned to the InitialState variant
            # self.net.set_working_variant('InitialState')
            # self.net.remove_variant(topo_scen_id)
        print(self.dc.scenario_distances)
        print(self.net.get_variant_ids())


if __name__ == '__main__':
    network = pp.network.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                              {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
    # print(pp.network.get_extensions_names())
    # net2 = deepcopy(network)
    obf_sim = ObfuscationSimulator(network, (2, 5))
    obf_sim.simulate()
