import numpy as np
import pandapower as pp
import warnings as wn

from pandapower.auxiliary import LoadflowNotConverged


class NetTransformer:
    def __init__(self, net: pp.pandapowerNet) -> None:
        self.net = net

    def transform(self, params: list[dict]) -> pp.pandapowerNet:
        try:
            for p in params:
                getattr(self, p.pop('obf_action'))(p)
            pp.runpp(self.net)
        except LoadflowNotConverged as e:
            raise e
        return self.net

    def create(self, params: dict) -> None:
        create_fct = getattr(pp, 'create_' + params.pop('eq_name'))
        create_fct(self.net, **params)

    def delete(self, params: dict) -> None:
        eqname = params.pop('eq_name')
        eqlist = getattr(self.net, eqname)
        eqlist = eqlist[eqlist['origin_id'] != params['origin_id']]
        setattr(self.net, eqname, eqlist)

    def transfer(self, params: dict) -> None:
        eqlist = getattr(self.net, params.pop('eq_name'))
        eqid = params.pop('origin_id')
        for k in params:
            eqlist.loc[eqlist['origin_id'] == eqid, k] = params[k]

    def tweak(self, params: dict) -> None:
        eqlist = getattr(self.net, params.pop('eq_name'))
        twcol = params.pop('qtity_name')
        eqlist[twcol] = eqlist[twcol].apply(self.noise, **params)

    def noise(self, x: float, dname: str, **params) -> float:
        try:
            distribution = getattr(np.random, dname)
            return x + distribution(**params)
        except AttributeError:
            wn.warn(
                f'This noise distribution does not exist : {dname}. The result will not be modified.')
            return x
