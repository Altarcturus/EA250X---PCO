import h5py

import pandas as pd


equip_name = ['load', 'gen', 'bus', 'line', 'shunt', 'trafo']
obf_action = ['tweak', 'create', 'delete']


tweak_name = ['noise', 'add', 'pct']

# f = h5py.File("data/tweak_params/scenarios/h5pyTest.hdf5", "w")
# create = f.create_group("Create")
# tweak = f.create_group("Tweak")
# delete = f.create_group("Delete")


filename = 'data/tweak_params/scenarios/ParamSet_Excel.xlsx'
file = pd.ExcelFile(filename)
for sn in file.sheet_names:
    df = pd.read_excel(file, sn)
    print(df.dtypes)
    if sn == 'Tweak':
        df.to_hdf(path_or_buf="data/tweak_params/scenarios/h5pyTest.hdf5", key="tweak")
    elif sn == 'Delete':
        df.to_hdf(path_or_buf="data/tweak_params/scenarios/h5pyTest.hdf5", key="delete")
    else:
        match str(sn).split('_')[1]:
            case 'Load':
                print('The Create_load df')

res = pd.read_hdf("data/tweak_params/scenarios/h5pyTest.hdf5", key='tweak')
print(res)