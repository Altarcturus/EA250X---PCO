import os
import numpy as np
import pandas as pd
import pandapower as pp
import matplotlib.pyplot as plt

from copy import deepcopy
from utils import read_cim, find_cap, apply_tweaks, apply_normal_noise


folder = os.path.join(os.getcwd(), 'example_cim')
init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                             'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])

# params = pd.DataFrame(
#     columns=['eq_type', 'eq_id', 'qtt_type', 'qtt_value'], dtype=object)
# params.loc[len(params)] = [
#     'load', '_0448d86a-c766-11e1-8775-005056c00008', 'p_mw', -200]

# caps = []
# for i in range(0, 300, 20):
#     new_net = deepcopy(init_net)
#     params.loc[0, 'qtt_value'] = i
#     apply_params(params, new_net)
#     cap = find_cap(new_net, 2, 0, 20)
#     caps.append(cap)

# plt.plot(caps)
# plt.show()


# tweak_params = pd.DataFrame(
#     columns=['eq_type', 'qtt_type', 'tweak_fct', 'tweak_args'], dtype=object)
# tweak_params.loc[len(tweak_params)] = ['load', 'p_mw', 'noise', {
#     'dname': 'normal', 'loc': 10, 'scale': 10}]
# tweak_params.loc[len(tweak_params)] = ['load', 'q_mvar', 'noise', {
#     'dname': 'normal', 'loc': 10, 'scale': 10}]
# # tweak_params.loc[len(tweak_params)] = ['load', 'p_mw', 'add', {'y': 15}]


# def run_test(net, bus, init, step, tweak_params, iterations=1):
#     caps = []
#     for i in range(iterations):
#         print(f'Iteration {i+1}/{iterations}')
#         new_net = deepcopy(net)
#         try:
#             apply_tweaks(new_net, type='func', params=tweak_params)
#         except Exception:
#             print('Aborting the process.')
#             break
#         cap = find_cap(new_net, bus, init, step)
#         caps.append(cap)
#     if len(caps) > 0:
#         print(caps)
#         print(np.mean(caps))


# run_test(init_net, 24, 0, 10, tweak_params, iterations=20)

tweak_params = pd.DataFrame(
    columns=['eq_type', 'qtt_type'], dtype=object)
tweak_params.loc[len(tweak_params)] = ['load', 'p_mw']


def run_test_nn(net, bus, init, step, loc, params):
    cap_means = []
    scales = []
    for k in range(0, 100, 5):
        scales.append(k)
        caps = []
        iterations = 20
        for i in range(iterations):
            print(f'Iteration {i+1}/{iterations}')
            new_net = deepcopy(net)
            apply_normal_noise(new_net, params=params, loc=loc, scale=k)
            print(f'Noise params: {loc}, {k}')
            cap = find_cap(new_net, bus, init, step)
            caps.append(cap)
        cap_means.append(np.mean(caps))
    plt.plot(scales, cap_means)
    plt.show()


run_test_nn(init_net, 15, 0, 10, 0, tweak_params)
