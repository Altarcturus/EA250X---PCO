import pandas as pd
import numpy as np
import pypowsybl as pp
import random

from DistanceComputer import DistanceComputer


class ValueObfuscator:
    def __init__(self, net: pp.network.Network) -> None:
        self.net = net
        self.dc = DistanceComputer()
        self.obf_params = pd.DataFrame(
            columns=['scenario_id', 'elt_name', 'arg_name', 'loc', 'scale']
        )
        self.elts_args = {
            'load': ['p0', 'q0']
            # 'line': ['r', 'x', 'g1', 'b1', 'g2', 'b2'],
            # 'generator': ['target_p', 'target_q', 'target_v', 'min_p', 'max_p', 'rated_s']
        }

    def fill_params(self, scenario_id, nb_modif: int = 2) -> None:
        pairs = [(elt_name, arg)
                 for elt_name, args in self.elts_args.items() for arg in args]
        selected_pairs = random.sample(pairs, nb_modif)
        for p in selected_pairs:
            self.obf_params.loc[len(self.obf_params)] = [
                scenario_id, p[0], p[1], 0.0, 5.0*random.random()
            ]

    def apply_laplace_noise(self, scenario_id:str, nb_iter: int) -> None:
        for i in range(nb_iter):
            variant = scenario_id + f'_I{i:03d}'
            self.net.clone_variant('InitialState', variant)
            self.net.set_working_variant(variant)
            scenario_params = self.obf_params.loc[self.obf_params['scenario_id'] == scenario_id]
            for _, row in scenario_params.iterrows():
                elt_list = getattr(self.net, f'get_{row['elt_name']}s')()
                noisy_values = pd.DataFrame(elt_list[row['arg_name']].apply(
                    lambda x: x + np.random.laplace(row['loc'], abs(x)*row['scale']/100)))
                getattr(self.net, f'update_{row['elt_name']}s')(noisy_values)
            lf_result = pp.loadflow.run_ac(self.net)[0]
            if lf_result.status == pp.loadflow.ComponentStatus.CONVERGED:
                # print('It converged!')
                pass
            else:
                print('An error occured during the computation.')
        self.net.set_working_variant('InitialState')
        for elt_name in ['load']:
            self.dc.compute_distances(self.net, elt_name, scenario_id)
        for i in range(nb_iter):
            self.net.remove_variant(scenario_id + f'_I{i:03d}')
        

    def create_scenarios(self, nb_scen):
        for scenario in range(nb_scen):
            scenario_id = f'Obf_N{scenario:03d}'
            self.fill_params(scenario_id)
            self.apply_laplace_noise(scenario_id, 10)
        self.net.set_working_variant('InitialState')
        print('Created the following scenarios:')
        print(self.obf_params)


if __name__ == '__main__':
    network = pp.network.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                              {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})
    print(network.get_lines().b1)
    valobf = ValueObfuscator(network)
    valobf.create_scenarios(10)
    # print(pp.loadflow.run_validation(network).valid)

    # network.set_working_variant('InitialState')
    pp.loadflow.run_ac(network)
    # print(network.get_working_variant_id(), '\n', network.get_loads())
    print(network.get_variant_ids())
