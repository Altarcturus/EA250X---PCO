import time

import pandas as pd
import numpy as np

import pypowsybl.network as pn
import pypowsybl.loadflow as lf

# Load or create a PowSyBl network model
# network = pn.create_ieee14() # type: ignore
network = pn.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                  {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
params = pn.get_import_parameters('CGMES')
post_processors = params.loc[params.index ==
                             'iidm.import.cgmes.post-processors', 'possible_values'].values
# print(network.get_buses()['name'].index)
# print(network.get_extension('substationPosition'))
# print(network.get_extension('linePosition'))
# print(network.get_lines().keys())
lf.run_ac(network)

parameter = pn.NadParameters(layout_type=pn.NadLayoutType.GEOGRAPHICAL)

network.write_network_area_diagram('data/be.svg', nad_parameters=parameter)

# network.write_single_line_diagram_svg('04636548-c766-11e1-8775-005056c00008', 'data/test.svg')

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
        self.lines = self.net.get_lines()
        self.scores = self.init_scores()

    def init_scores(self) -> pd.DataFrame:
        busids = [bid for bid in self.net.get_buses()['name'].index]
        return pd.DataFrame(columns=busids, index=busids, dtype=int)

    def rec_score(self, initbus: str, tmpbus: str, count: int = 1):
        buses: pd.Series[str] = pd.concat(
            [self.lines.loc[self.lines['bus1_id'] == tmpbus, 'bus2_id'],
             self.lines.loc[self.lines['bus2_id'] == tmpbus, 'bus1_id']])
        for b2 in buses.values:
            old_score = self.scores.at[initbus, b2]
            if isinstance(old_score, (int, float)):
                if (pd.isna(old_score)) or (old_score > count):
                    self.scores.at[initbus, b2] = count
                    self.rec_score(initbus, b2, count+1)

    def fill_scores(self):
        print(f'Calculating scores...')
        start = time.time()
        for b in self.scores.columns:
            self.scores.loc[b, b] = 0.0
            self.rec_score(b, b)
        end = time.time()
        print(f'Runtime: {end-start} s.')

    def mover(self, eltname, eltid, busid):
        updater = getattr(network, f'update_{eltname}s')
        updater(id=eltid, bus_id=busid)

    def move(self, eqtype: str, eqid: str, alpha=16.0, epsilon=1.0) -> None:
        # The score fct must return a higher value if the busses are close to each other -> to define clearly!
        updater = getattr(self.net, f'update_{eqtype}s')
        eqlist = getattr(self.net, f'get_{eqtype}s')()
        busid = eqlist.loc[eqid, 'bus_id']
        weights = pd.Series(np.exp(epsilon*self.scores[busid]/(2*alpha)))
        sample = weights.sample(n=1, weights=weights.values)
        updater(id=eqid, bus_id=sample.index[0])

print(network.get_loads())
topobf = TopologyObfuscator(network)
topobf.fill_scores()
topobf.move('load', '0448d86a-c766-11e1-8775-005056c00008')
print(network.get_loads())
# network.save('data/network.xml', format='CGMES')
