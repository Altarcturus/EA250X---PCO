import time
import inspect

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
                    self.scores.at[initbus, b2] = -count
                    self.rec_score(initbus, b2, count+1)

    def fill_scores(self):
        print(f'Calculating scores...')
        start = time.time()
        for b in self.scores.columns:
            self.scores.loc[b, b] = 0.0
            self.rec_score(b, b)
        end = time.time()
        print(f'Runtime: {end-start} s.')

    # def mover(self, eltname, eltid, busid):
    #     updater = getattr(network, f'update_{eltname}s')
    #     updater(id=eltid, bus_id=busid)

    # def get_real_ids(self, busid) -> tuple[str, str]:
    #     vlid = str(self.net.get_buses().loc[busid, 'voltage_level_id'])
    #     buses = self.net.get_bus_breaker_topology(vlid).buses
    #     return vlid, buses.index[buses['bus_id'] == busid][0]

    def get_elt_dict(self, eltlist: pd.DataFrame, eltid: str) -> dict:
        keys = ['name', 'type', 'p0', 'q0',  'b1', 'b2', 'g1', 'g2', 'r', 'x',
                'energy_source', 'max_p', 'min_p' 'target_p', 'target_q', 'rated_s', 'target_v']
        res = {}
        elt = eltlist.loc[eltid]
        self.net.remove_elements(eltid)
        for k in keys:
            try:
                res[k] = elt[k]
            except KeyError as e:
                print(f'Key not found: {k}')
        return res

    # def get_elt_params(self, eltname, eltid):
    #     res = {}
    #     elt = getattr(self.net, f'get_{eltname}s')().loc[eltid]
    #     self.net.remove_elements(eltid)
    #     creationArgs = list(inspect.signature(
    #         getattr(self.net, f'create_{eltname}s')).parameters.keys())
    #     print(creationArgs)
    #     for arg in creationArgs:
    #         try:
    #             res[arg] = elt[arg]
    #         except KeyError as e:
    #             print(e)
    #     return res

    # def move_single_bus(self, eltname: str, eltid: str, alpha=16.0, epsilon=1.0):
    #     eltlist = getattr(self.net, f'get_{eltname}s')()
    #     busid = eltlist.loc[eltid, 'bus_id']
    #     weights = pd.Series(np.exp(epsilon*self.scores[busid]/(2*alpha)))
    #     sample = weights.sample(n=1, weights=weights.values)
    #     newbusid, vlid = self.get_real_ids(sample.index[0])
    #     params = self.get_elt_dict(eltlist, eltid)
    #     self.net.create_loads(id=eltid, bus_id=newbusid,
    #                           voltage_level_id=vlid, **params)

    def move_bus(self, busid: str, alpha=16.0, epsilon=1.0) -> tuple[str, str]:
        weights = pd.Series(np.exp(epsilon*self.scores[busid]/(2*alpha)))
        sample = weights.sample(n=1, weights=weights.values)
        vlid = str(self.net.get_buses(
                    ).loc[sample.index[0], 'voltage_level_id'])
        buses = self.net.get_bus_breaker_topology(vlid).buses
        return vlid, buses.index[buses['bus_id'] == sample.index[0]][0]

    def move_single_elt(self, eltname, eltid) -> None:
        eltlist = getattr(self.net, f'get_{eltname}s')()
        busid = eltlist.loc[eltid, 'bus_id']
        vlid, newbusid = self.move_bus(busid)
        params = self.get_elt_dict(eltlist, eltid)
        creator = getattr(self.net, f'create_{eltname}s')
        try:
            creator(id=eltid, bus_id=newbusid, voltage_level_id=vlid, **params)
        except ValueError as e:
            print(f'Creation error: {e}')

    def move_line(self, eltid: str, alpha=16.0, epsilon=1.0):
        eltlist = self.net.get_lines()
        ids = {'id': eltid, 'voltage_level1_id': '',
               'bus1_id': '', 'voltage_level2_id': '', 'bus2_id': ''}
        for i in range(2):
            busid = str(eltlist.loc[eltid, f'bus{i+1}_id'])
            ids[f'voltage_level{i+1}_id'], ids[f'bus{i+1}_id'] = self.move_bus(
                busid)
        params = self.get_elt_dict(eltlist, eltid)
        self.net.create_lines(**ids, **params)


# print(network.get_loads())
# print(network.get_buses())
# print(network.get_voltage_levels())
# print(network.get_lines())
print(network.get_loads())
print(network.get_generators())
print(network.get_bus_breaker_topology(
    '0484f70a-c766-11e1-8775-005056c00008').buses)
# network.create_loads(id='TestLoad', bus_id='04689561-c766-11e1-8775-005056c00008',
#                      voltage_level_id='0484f70a-c766-11e1-8775-005056c00008', p0=100.0, q0=10.0)
topobf = TopologyObfuscator(network)
topobf.fill_scores()
# load id: 0448d86a-c766-11e1-8775-005056c00008
# line id: 044cd006-c766-11e1-8775-005056c00008
# generator id: 044ca8f0-c766-11e1-8775-005056c00008
topobf.move_single_elt('load', '0448d86a-c766-11e1-8775-005056c00008')
print(network.get_loads())
# network.save('data/network.xml', format='CGMES')


# Need to get the bus id from the bus_breaker_topology df (id column, the bus_id column being the vl id with _0)
