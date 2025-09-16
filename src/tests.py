import pandas as pd

data = pd.read_json('data/tweak_params/scenarios/ParamSet_01.json')
print(data)
print(data.loc[data['scenario'] == 1])
# for i in range(3):
#     print(pd.DataFrame(data.loc[data['scenario'] == i+1, 'twparams'].iloc[0]))
