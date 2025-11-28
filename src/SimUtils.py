import numpy as np
import pandas as pd
import networkx as nx
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from zipfile import ZipFile
from typing import Iterable, Sized
from collections.abc import Collection

LINE_DATA = pd.DataFrame({
    'c_nf_per_km': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'r_ohm_per_km': [0.162, 0.2647, 0.822, 0.4917, 1.3207, 2.0167],
    'x_ohm_per_km': [0.0832, 0.0823, 0.0847, 0.2847, 0.321, 0.3343],
    'max_i_ka': [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    'type': ['cs', 'cs', 'cs', 'ol', 'ol', 'ol']}, index=pd.Index(['UG1', 'UG2', 'UG3', 'OH1', 'OH2', 'OH3'], name='id'))


def apply_ln(df: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    noisy_df = df.copy()
    for _, row in params.iterrows():
        # Line length is specific because not stored directly
        if row.elt_name == 'line' and row.arg_name == 'length':
            noisy_df['r'] = noisy_df['r'].apply(
                lambda x: x*(1+np.random.laplace(row.avg_pct, row.scale)))
            noisy_df['x'] = noisy_df.apply(get_x_from_r, axis=1)
        else:
            noisy_df[row.arg_name] = noisy_df[row.arg_name].apply(
                lambda x: x*(1+np.random.laplace(row.avg_pct, row.scale)))
    return noisy_df


def connect_elts(net: nw.Network, elts) -> None:
    for e in elts:
        net.connect(e)

# TODO - Check for operational limits in the pandapower creation file -> used as limits for us too


def create_cigre_lv(filepath: str) -> nw.Network:
    with ZipFile(filepath) as z:
        data_files = [f for f in z.namelist() if f.endswith('.csv')]
        df_list = []
        for csv_file in data_files:
            with z.open(csv_file) as f:
                df = pd.read_csv(f, index_col='id')
                df_list.append(df)

    net = nw.create_empty()
    net.create_substations(df_list[8])
    net.create_voltage_levels(df_list[6])
    net.create_buses(df_list[0])
    net.create_lines(df_list[2])
    net.create_loads(df_list[3])
    net.create_2_windings_transformers(df_list[5])
    net.create_generators(df_list[1])
    net.create_switches(df_list[4])
    net.create_extensions('substationPosition', df_list[7])

    lf.run_ac(net)
    return net


def fill_false(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(value=False, inplace=False)


def get_bus_in_vl(net: nw.Network, vl_id: str) -> str:
    buses = net.get_buses()
    buses_at_voltage = buses.loc[buses['voltage_level_id'] == vl_id]
    return np.random.choice(buses_at_voltage.index)


def create_fake_line(net, vl1_id: str, vl2_id: str, type: str = 'UG1') -> None:
    def _get_random_bus_and_substation(vl_id):
        buses = net.get_bus_breaker_topology(vl_id).buses
        bus_id = np.random.choice(buses.index)
        sub_id = net.get_voltage_levels().loc[vl_id, 'substation_id']
        return bus_id, sub_id

    def _haversine(lat1, lon1, lat2, lon2):
        R = 6371  # Radius of Earth in kilometers
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        sin_dlat = np.sin((lat2 - lat1) / 2)**2
        sin_dlon = np.sin((lon2 - lon1) / 2)**2
        a = sin_dlat + np.cos(lat1) * np.cos(lat2) * sin_dlon
        c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
        distance = R * c
        return distance

    bus1_id, sub1 = _get_random_bus_and_substation(vl1_id)
    bus2_id, sub2 = _get_random_bus_and_substation(vl2_id)

    positions = net.get_extensions('substationPosition')
    lat1, lon1 = positions.loc[sub1]
    lat2, lon2 = positions.loc[sub2]
    length = _haversine(lat1, lon1, lat2, lon2)

    line_id = f"{type}_{bus1_id}_{bus2_id}"
    r = LINE_DATA.loc[type, 'r_ohm_per_km']*length
    x = LINE_DATA.loc[type, 'x_ohm_per_km']*length

    net.create_lines(
        id=line_id,
        voltage_level1_id=vl1_id, connectable_bus1_id=bus1_id,
        voltage_level2_id=vl2_id, connectable_bus2_id=bus2_id,
        r=r, x=x, g1=0.0, b1=0.0, g2=0.0, b2=0.0
    )
    print(f"Created Line {line_id} of length {length:.03f} km.")


def get_noise_args(n_args: pd.Series) -> list[str]:
    res = []
    for arg in n_args:
        if arg == 'length':
            res.extend(['r', 'x'])
        else:
            res.append(arg)
    return res


def get_real_bus_id(bus_id: str, net: nw.Network) -> str:
    if bus_id == '':
        return ''
    else:
        bus_list = net.get_buses()
        try:
            vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
            buses_at_voltage = net.get_bus_breaker_topology(vl_id).buses
            return buses_at_voltage.index[buses_at_voltage.bus_id == bus_id][0]
        except KeyError as e:
            print(f"The bus {bus_id} doesn't exist.")
            print(bus_list)
            raise e


def get_x_from_r(row: pd.Series) -> float:
    line_id = str(row.name)[:3]
    line_length = row['r']/LINE_DATA.loc[line_id, 'r_ohm_per_km']
    return line_length*LINE_DATA.loc[line_id, 'x_ohm_per_km']


def graph_from_net(net) -> nx.Graph:
    topo_graph = nx.Graph()

    # Connected lines become edges, vertices are automatically created
    net_lines: pd.DataFrame = net.get_lines()
    connected_lines = net_lines.loc[net_lines['connected1']
                                    & net_lines['connected2']]
    edges = list(
        zip(connected_lines['voltage_level1_id'], connected_lines['voltage_level2_id']))
    topo_graph.add_edges_from(edges)

    # Merging vertices for the trafos, since there is no line between the two sides
    net_trafos = net.get_2_windings_transformers()
    for b1, b2 in zip(net_trafos['voltage_level1_id'], net_trafos['voltage_level2_id']):
        topo_graph = nx.contracted_nodes(
            topo_graph, b1, b2, self_loops=False)

    return topo_graph


def load_network(filepath: str, format: str) -> nw.Network:
    match format:
        case 'CIGRE':
            return create_cigre_lv(filepath)
        case 'CGMES':
            return nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
        case _:
            return nw.create_empty()


# def minkowski_rel(vec1: pd.Series, vec2: pd.Series, p: int = 2) -> float:
#     def _mag():
#         if p != 0:
#             return sum((sum(x**p for x in v)) for v in zip(vec1, vec2))**(1/p)
#         else:
#             return max(max(x for x in v) for v in zip(vec1, vec2))

#     def minkowski() -> float:
#         if p != 0:
#             return (sum(np.abs(x-y)**p for x, y in zip(vec1, vec2)))**(1/p)
#         else:
#             return max(np.abs(x-y) for x, y in zip(vec1, vec2))

#     mag = _mag()
#     if mag != 0.0:
#         return 2*minkowski()/(mag)
#     else:
#         return mag


def minkowski(vec1: Collection, vec2: Collection, p: int = 2) -> float:
    if p != 0:
        return (sum(abs(x-y)**p for x, y in zip(vec1, vec2))/len(vec1))**(1/p)
    else:
        return max(abs(x-y) for x, y in zip(vec1, vec2))


def normalize(dataset: pd.Series) -> pd.Series:
    return round(100 * abs(dataset / sum(dataset)), 3)


def read_cim(filepath: str) -> nw.Network:
    # 'data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'
    return nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})


def save_record(data: pd.DataFrame, name: str) -> None:
    filepath = f'data/save/{name}.csv'
    data.to_csv(filepath, index_label='id')
