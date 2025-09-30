import pandas as pd
import numpy as np

import pypowsybl as pp

from typing import Any


network = pp.network.create_empty()
network.create_substations(id=['S1', 'S2'])
voltage_levels = pd.DataFrame.from_records(index='id', data=[
    {'substation_id': 'S1', 'id': 'VL1',
        'topology_kind': 'BUS_BREAKER', 'nominal_v': 400},
    {'substation_id': 'S2', 'id': 'VL2',
        'topology_kind': 'BUS_BREAKER', 'nominal_v': 400},
])
network.create_voltage_levels(voltage_levels)
network.create_buses(id=['B1', 'B2'], voltage_level_id=['VL1', 'VL2'])
network.create_lines(id='LINE', voltage_level1_id='VL1', bus1_id='B1',
                     voltage_level2_id='VL2', bus2_id='B2',
                     b1=0, b2=0, g1=0, g2=0, r=0.5, x=10)
network.create_loads(id='LOAD', voltage_level_id='VL2',
                     bus_id='B2', p0=100, q0=10)
network.create_generators(id='GEN', voltage_level_id='VL1', bus_id='B1',
                          min_p=0, max_p=200, target_p=100,
                          voltage_regulator_on=True, target_v=400)

res = pp.loadflow.run_ac(network)

load = network.get_loads().loc['LOAD', :]
print(load)
network.remove_elements('LOAD')
params = load.to_dict()
params.pop('p')
params.pop('q')
params.pop('i')
params.pop('bus_id')
params.pop('connected')
params.pop('voltage_level_id')

params2 = {'name': '', 'type': 'UNDEFINED', 'p0': 0.0, 'q0': 0.0}

for key in params2:
    params2[key] = load[key]
network.create_loads(id='LOAD', bus_id='B1',
                     voltage_level_id='VL1', **params)  # type: ignore
print(network.get_buses())
print(network.get_loads())
print(network.get_bus_breaker_topology('VL1').buses)
print(network.validate())
print(str(res[0].status))
