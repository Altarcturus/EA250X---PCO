import numpy as np
import pandapower as pp

from pandapower.auxiliary import LoadflowNotConverged


class NetTransformer:
    def __init__(self, net: pp.pandapowerNet) -> None:
        self.net = net

    def transform(self, params: list[dict]) -> pp.pandapowerNet:
        try:
            for p in params:
                getattr(self, p.pop('obf_action'))(p)
            pp.runpp(self.net)
        except LoadflowNotConverged:
            print(f'The network crashed for the following scenario: {params}')
        return self.net

    def create(self, params: dict) -> None:
        create_fct = getattr(pp, 'create_' + params.pop('eq_name'))
        create_fct(self.net, **params)

    def delete(self, params: dict) -> None:
        eqname = params.pop('eq_name')
        eqlist = getattr(self.net, eqname)
        eqlist = eqlist[eqlist['origin_id'] != params['origin_id']]
        setattr(self.net, eqname, eqlist)

    def tweak(self, params: dict) -> None:
        eqlist = getattr(self.net, params.pop('eq_name'))
        twcol = params.pop('qtity_name')
        eqlist[twcol] = eqlist[twcol].apply(self.noise, **params)

    def noise(self, x: float, dname: str, **params) -> float:
        try:
            distribution = getattr(np.random, dname)
            return x + distribution(**params)
        except AttributeError:
            print(
                f'This noise distribution does not exist : {dname}. The result will not be modified.')
            return x
