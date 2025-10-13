import numpy as np
import pandas as pd
import pypowsybl.network as nw
import pypowsybl.loadflow as lf

from zipfile import ZipFile

class SimUtils:

# TODO - Check for operational limits in the pandapower creation file -> used as limits for us too
    @staticmethod
    def create_cigre_lv(filepath: str) -> nw.Network:

        with ZipFile(filepath) as z:
            data_files = [f for f in z.namelist() if f.endswith('.csv')]
            df_list = []
            for csv_file in data_files:
                with z.open(csv_file) as f:
                    df = pd.read_csv(f, index_col='id')
                    df_list.append(df)

        #xlsx = pd.ExcelFile(datafile)
        # vl_data = pd.read_csv(f'{datafolder}/CIGRE_LV_VoltageLevels.csv', index_col='id')
        # gen_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Gens.csv', index_col='id')
        # bus_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Buses.csv', index_col='id')
        # load_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Loads.csv', index_col='id')
        # line_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Lines.csv', index_col='id')
        # trafo_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Trafos.csv', index_col='id')
        # switch_data = pd.read_csv(f'{datafolder}/CIGRE_LV_Switches.csv', index_col='id')

        # line_data = pd.read_excel(xlsx, 'Lines', index_col='id')
        # bus_data = pd.read_excel(xlsx, 'Buses', index_col='id')
        # vl_data = pd.read_excel(xlsx, 'Vol Lvl', index_col='id')
        # switch_data = pd.read_excel(xlsx, 'Switches', index_col='id')
        # gen_data = pd.read_excel(xlsx, 'Ext Grid', index_col='id')
        # trafo_data = pd.read_excel(xlsx, 'Trafos', index_col='id')
        # load_data = pd.read_excel(xlsx, 'Loads', index_col='id')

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
    def read_cim(filepath:str) -> nw.Network:
        # 'data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'
        return nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
    
    @staticmethod
    def save_record(data: pd.DataFrame, name: str):
        filepath = f'data/save/{name}.csv'
        data.to_csv(filepath)
        
if __name__ == '__main__':
    net = SimUtils.create_cigre_lv('data/CIGRE_LV.zip')
    net.update_loads(id='LDC19', p0=0.5)
    print(lf.Parameters())
    res = lf.run_ac(net)[0]
    print(res.status)
