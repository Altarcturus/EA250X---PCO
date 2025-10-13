import pandas as pd
import numpy as np
import pypowsybl.network as nw
import pypowsybl.loadflow as lf
import random

from old.SimData import SimulationData
from old.CapCal import CapacityCalculator


class ValueObfuscator:
    def __init__(self, net: nw.Network, scen_id: str, sim_data: SimulationData) -> None:
        self.sim_data = sim_data
        self.net = net
        self.scen_id = f'{scen_id}_N000'
        self.noise_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale'],
            index=pd.RangeIndex(0, name='noise_params')
        )
        self.elts_args = {
            # 'load': ['p0', 'q0'],
            'line': ['r', 'x', 'b1', 'b2'],
            # 'generator': ['target_p', 'target_q', 'target_v', 'min_p', 'max_p', 'rated_s']
        }

    def update_scen_id(self) -> None:
        next_id = int(self.scen_id[-3:])+1
        self.scen_id = f'{self.scen_id[:-3]}{next_id:03d}'

    def get_noise_params(self) -> pd.DataFrame:
        return self.noise_params

    def blur(self, nb_iter: int, cap_calc) -> None:
        self.update_scen_id()
        self.fill_params()
        self.sim_data.init_distance_frames(self.net)
        self.apply_laplace_noise(nb_iter, cap_calc)
        self.sim_data.save_scen_distances(self.scen_id)

    def fill_params(self, nb_modif: int = 4) -> None:
        pairs = [(elt_name, arg)
                 for elt_name, args in self.elts_args.items() for arg in args]
        selected_pairs = random.sample(pairs, nb_modif)
        for p in selected_pairs:
            self.noise_params.loc[len(self.noise_params)] = [
                self.scen_id, p[0], p[1], 0.0, 1.0*random.random()
            ]

    def apply_laplace_noise(self, nb_iter: int, cap_calc: CapacityCalculator) -> None:
        for i in range(nb_iter):
            variant = self.scen_id + f'_I{i+1:03d}'
            print(variant)
            self.net.clone_variant(self.scen_id[:5], variant)
            self.net.set_working_variant(variant)
            scenario_params = self.noise_params.loc[
                self.noise_params['scenario_id'] == self.scen_id]
            for _, row in scenario_params.iterrows():
                elt_list = getattr(self.net, f'get_{row['elt_name']}s')()

                noisy_values = pd.DataFrame(elt_list[row['arg_name']].apply(
                    lambda x: x + np.random.laplace(row['loc'], abs(x)*row['scale']/100)))
                getattr(self.net, f'update_{row['elt_name']}s')(noisy_values)
            cap_calc.calculate(self.net, variant)
            lf_result = lf.run_ac(self.net)[0]
            self.sim_data.save_iter_distances(self.net, variant)
            self.net.set_working_variant(self.scen_id[:5])
            self.net.remove_variant(variant)
