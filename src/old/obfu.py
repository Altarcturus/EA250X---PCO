from NetworkCreator import NetworkCreator
import matplotlib.pyplot as plt
import numpy as np


bustest = {
    'name': ['bus1', 'bus2', 'bus3', 'bus4', 'bus5', 'bus6', 'bus7', 'bus8'],
    'vn_kv': [220, 220, 220, 220, 220, 220, 220, 220]
}
linesmat = np.array([
    [0, 62.5, 0, 0, 0, 0, 0, 0],
    [0, 0, 100, 0, 0, 200, 0, 112.5],
    [0, 0, 0, 100, 0, 0, 0, 0],
    [0, 0, 0, 0, 150, 0, 0, 0],
    [0, 0, 0, 0, 0, 150, 0, 0],
    [0, 0, 0, 0, 0, 0, 90, 0],
    [0, 0, 0, 0, 0, 0, 0, 90],
    [0, 0, 0, 0, 0, 0, 0, 0]
])
linesparams = (0.05, 0.5, (3e-6/(2*np.pi*50))*1e9, 5)
loadstest = {
    'name': ['load4', 'load5', 'load6', 'load8'],
    'bus': [3, 4, 5, 7],
    'p_mw': [167.6, 0, 204.5, 210],
    'q_mvar': [30, 5.3, 10, 30]
}
genstest = {
    'name': ['gen7'],
    'bus': [6],
    'p_mw': [212.5]
}
extgrid = {
    'bus': [0]
}
shunttests = [
    {
        'name': ['shunt3'],
        'bus': [2],
        'p_mw': [0],
        'q_mvar': [100]
    },
    {
        'name': ['shunt3'],
        'bus': [2],
        'p_mw': [0],
        'q_mvar': [110]
    },
    {
        'name': ['shunt3'],
        'bus': [2],
        'p_mw': [0],
        'q_mvar': [75]
    },
    {
        'name': ['shunt3'],
        'bus': [2],
        'p_mw': [0],
        'q_mvar': [150]
    }]


res = []
for i in range(4):
    builder = NetworkCreator(bustest, linesmat, linesparams,
                             genstest, loadstest, extgrid, shunttests[i])
    builder.build_grid()
    builder.run_load_flow()
    res.append(builder.get_results()['vm_pu'])
plt.plot(res)
plt.show()
