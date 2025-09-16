import os
import pandapower as pp

from utils import read_cim
from TweakParams import NetTweaker, ResDisplay


def main():
    # Creating the net
    folder = os.path.join(os.getcwd(), 'data/example_cim')
    init_net = read_cim(folder, ['CGMES_v2.4.15_SmallGridTestConfiguration_Boundary_v3.0.0.zip',
                                 'CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip'])

    # Applying the tweaks to the data
    tp = NetTweaker()
    tp.set_params_from_file('data/tweak_params/scenarios/ParamSet_01.json')
    res = tp.apply_tweaks(init_net, iterations=100)
    pp.runpp(init_net)

    # Displaying the results
    rdisplay = ResDisplay(init_net)
    rdisplay.euclid_display(res)


if __name__ == "__main__":
    main()
