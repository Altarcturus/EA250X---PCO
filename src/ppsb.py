import pandas as pd
import numpy as np

import pypowsybl.network as pn
import pypowsybl.loadflow as lf

# Load or create a PowSyBl network model
# network = pn.create_ieee14() # type: ignore
network = pn.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip', {'iidm.import.cgmes.post-processors': 'cgmesGLImport'}) 
params = pn.get_import_parameters('CGMES')
post_processors = params.loc[params.index == 'iidm.import.cgmes.post-processors', 'possible_values'].values
print(network.get_buses()['name'].index)
# print(network.get_extension('substationPosition'))
# print(network.get_extension('linePosition'))
#print(network.get_lines().keys())
lf.run_ac(network)

parameter = pn.NadParameters(layout_type=pn.NadLayoutType.GEOGRAPHICAL)

network.write_network_area_diagram('data/be.svg', nad_parameters=parameter)
#network.write_single_line_diagram_svg('04636548-c766-11e1-8775-005056c00008', 'data/test.svg')

# def move(row, alpha=100.0, epsilon=1.0):
#     # The score fct must return a higher value if the busses are close to each other -> to define clearly!
#     # scores = get_score(busid) -> one score with each bus of the network -> could do a Df with all the scores at once
#     weights = pd.Series(np.exp(epsilon*scores/(2*alpha)))
#     sample = weights.sample(n=1, weights=weights.values)
#     row['bus'] = sample.index[0]
#     return row

class TopologyObfuscator:
    def __init__(self, net: pn.Network) -> None:
        self.net = net
        self.scores = self.init_scores()
        
    def init_scores(self) -> pd.DataFrame:
        busids = [bid for bid in self.net.get_buses()['name'].index]
        scores = pd.DataFrame(columns=busids, index=busids, dtype=float)
        for b in scores.columns:
            scores.loc[b, b] = 0.0
        return scores

    def score(self, busid:str):
        lines = self.net.get_lines()
        lines1: pd.Series[str] = lines.loc[lines['bus1_id'] == busid, 'bus2_id']
        # print(lines1)
        lines2 = lines.loc[lines['bus2_id'] == busid]
        for b2 in lines1.values:
            print(self.scores.at[busid, b2])
            self.scores.at[busid, b2] = min(1.0, self.scores.at[busid, b2])




    def mover(self, eltname, eltid, busid):
        updater = getattr(network, f'update_{eltname}s')
        updater(id=eltid, bus_id=busid)

topobf = TopologyObfuscator(network)
print(topobf.scores)
topobf.score('0457f394-c766-11e1-8775-005056c00008_0')
network.save('data/network.xml', format='CGMES')


