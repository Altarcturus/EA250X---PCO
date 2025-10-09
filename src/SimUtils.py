import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf


class SimUtils:
    @staticmethod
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
    
    @staticmethod
    def get_real_bus_id(bus_id: str, net: nw.Network) -> str:
        if bus_id == '':
            return ''
        else:
            bus_list = net.get_buses()
            vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
            buses_at_voltage = net.get_bus_breaker_topology(vl_id).buses
            return buses_at_voltage.index[buses_at_voltage['bus_id'] == bus_id][0]
        
    @staticmethod
    def minkowski_rel(vec1: pd.Series, vec2: pd.Series, p: int = 2) -> float:
        mag = sum(np.sqrt(sum(x**2 for x in v)) for v in [vec1, vec2])

        def minkowski(vec1: pd.Series, vec2: pd.Series, p: int) -> float:
            if p != 0:
                return (sum(np.abs(x-y)**p for x, y in zip(vec1, vec2)))**(1/p)
            else:
                return max(np.abs(x-y) for x, y in zip(vec1, vec2))
            
        if mag != 0.0:
            return 2*minkowski(vec1, vec2, p)/(mag)
        else:
            return 0.0
    
    @staticmethod
    def save_record(data: pd.DataFrame, name: str):
        filepath = f'data/save/{name}'
        data.to_csv(filepath)
        

