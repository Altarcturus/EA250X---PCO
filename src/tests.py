import os
import pandas as pd
import numpy as np
import warnings as wn
import pandapower as pp
import matplotlib.pyplot as plt

from pandapower.topology import calc_distance_to_bus

from utils import read_cim

wn.filterwarnings("ignore", category=FutureWarning)

# Creating the net
folder = os.path.join(os.getcwd(), 'data/example_cim')
init_net = read_cim(folder, run_lf=True)

# Gives a random bus from a specified input bus, following a probability distribution 
# Could be used to move loads, gen, shunts
def move(row, net, alpha=100.0, epsilon=1.0):
    # The score fct must return a higher value if the busses are close to each other -> to define clearly!
    scores = 1/(calc_distance_to_bus(net, row['bus'])+1)
    weights = pd.Series(np.exp(epsilon*scores/(2*alpha)))
    sample = weights.sample(n=1, weights=weights.values)
    row['bus'] = sample.index[0]
    return row


def move_loads(net: pp.pandapowerNet, alpha=100.0, epsilon=1.0):
    net.load = net.load.apply(move, axis=1, args=(net, alpha, epsilon))


    

move_loads(init_net)
print(init_net.load)