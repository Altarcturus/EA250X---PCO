import pandas as pd
import numpy as np


class ObfGenerator:
    def __init__(self, net, nscen, mscore) -> None:
        self.net = net
        self.nscen = nscen
        self.mscore = mscore
        self.params = pd.DataFrame()

    def gen_tweaks(self, eqname, mscale=10.0):
        for s in range(self.nscen):
            scale = mscale*np.random.random()
            self.params[len(self.params)] = {'n_scenario': s+1, 'odf_action': 'tweak',
                                             'eq_name': eqname, 'dname': 'laplace', 'loc': 0.0, 'scale': scale}
