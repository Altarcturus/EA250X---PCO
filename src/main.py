import os
import numpy as np
import pandapower as pp

from copy import deepcopy
from utils import read_cim
from entity.ParamParser import ParamParser
from entity.NetTransformer import NetTransformer
from entity.ResDisplay import ResDisplay


def main():
    # Creating the net
    folder = os.path.join(os.getcwd(), 'data/example_cim')
    init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                                'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])
    pp.runpp(init_net)

    # Reading the parameter file
    parser = ParamParser('data/tweak_params/scenarios/Meta_Params.json',
                        'data/tweak_params/scenarios/Params_csv.csv')
    params_table = parser.parse()

    # Modifying the net
    iterations = 100
    resnets = np.zeros((len(params_table), iterations), dtype=pp.pandapowerNet)
    for s in range(len(params_table)):
        for i in range(iterations):
            print(f'Iteration {i+1}/{iterations}')
            transformer = NetTransformer(deepcopy(init_net))
            new_net = transformer.transform(deepcopy(params_table[s]))
            resnets[s, i] = new_net

    # Displaying the results
    display = ResDisplay()
    display.display_euclid(init_net, resnets)


if __name__ == "__main__":
    main()
