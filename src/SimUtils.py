import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from zipfile import ZipFile
from typing import Iterable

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
    net.create_substations(id='S1')
    net.create_voltage_levels(df_list[6])
    net.create_buses(df_list[0])
    net.create_lines(df_list[2])
    net.create_loads(df_list[3])
    net.create_2_windings_transformers(df_list[5])
    net.create_generators(df_list[1])
    net.create_switches(df_list[4])

    lf.run_ac(net)
    return net


def fill_false(df: pd.DataFrame) -> pd.DataFrame:
    return df.fillna(value=False, inplace=False)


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
        vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
        buses_at_voltage = net.get_bus_breaker_topology(vl_id).buses
        return buses_at_voltage.index[buses_at_voltage.bus_id == bus_id][0]


def get_x_from_r(row: pd.Series) -> float:
    line_id = str(row.name)[:3]
    line_length = row['r']/LINE_DATA.loc[line_id, 'r_ohm_per_km']
    return line_length*LINE_DATA.loc[line_id, 'x_ohm_per_km']


def load_network(filepath: str, format: str) -> nw.Network:
    match format:
        case 'CIGRE':
            return create_cigre_lv(filepath)
        case 'CGMES':
            return nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
        case _:
            return nw.create_empty()


def minkowski_rel(vec1: pd.Series, vec2: pd.Series, p: int = 2) -> float:
    mag = sum(np.sqrt(sum(x**2 for x in v)) for v in (vec1, vec2))

    def minkowski(vec1: pd.Series, vec2: pd.Series, p: int) -> float:
        if p != 0:
            return (sum(np.abs(x-y)**p for x, y in zip(vec1, vec2)))**(1/p)
        else:
            return max(np.abs(x-y) for x, y in zip(vec1, vec2))

    if mag != 0.0:
        return 2*minkowski(vec1, vec2, p)/(mag)
    else:
        return 0.0


def read_cim(filepath: str) -> nw.Network:
    # 'data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'
    return nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})


def save_record(data: pd.DataFrame, name: str) -> None:
    filepath = f'data/save/{name}.csv'
    data.to_csv(filepath, index_label='id')
