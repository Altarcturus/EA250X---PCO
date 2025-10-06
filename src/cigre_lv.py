import pandas as pd

import pypowsybl.network as nw
import pypowsybl.loadflow as lf


def create_cigre_lv(datafile: str) -> nw.Network:
    xlsx = pd.ExcelFile(datafile)
    line_data = pd.read_excel(xlsx, 'Lines', index_col='id')
    bus_data = pd.read_excel(xlsx, 'Buses', index_col='id')
    vl_data = pd.read_excel(xlsx, 'Vol Lvl', index_col='id')
    switch_data = pd.read_excel(xlsx, 'Switches', index_col='id')
    gen_data = pd.read_excel(xlsx, 'Ext Grid', index_col='id')
    trafo_data = pd.read_excel(xlsx, 'Trafos', index_col='id')
    load_data = pd.read_excel(xlsx, 'Loads', index_col='id')

    net = nw.create_empty()
    net.create_substations(id='S1')
    net.create_voltage_levels(vl_data)
    net.create_buses(bus_data)
    net.create_lines(line_data)
    net.create_loads(load_data)
    net.create_2_windings_transformers(trafo_data)
    net.create_generators(gen_data)
    net.create_switches(switch_data)

    lf.run_ac(net)
    return net


if __name__ == '__main__':
    network = create_cigre_lv('data/CIGRE_LV_data.xlsx')
    network.write_single_line_diagram_svg('VL19', 'CIGRE.svg')
