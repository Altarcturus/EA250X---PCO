import pandapower as pp


class NetworkCreator:
    def __init__(self, buslist, linesmat, linesparams, gens, loads, extgrid, shunts):
        self.net = pp.create_empty_network()
        self.buslist = buslist
        self.linesmat = linesmat
        self.linesparams = linesparams
        self.gens = gens
        self.loads = loads
        self.extgrid = extgrid
        self.shunts = shunts

    def build_grid(self):
        self.create_bus()
        self.create_lines()
        self.create_gens()
        self.create_loads()
        self.create_extgrid()
        self.create_shunts()

    def create_bus(self):
        for i in range(len(self.buslist['name'])):
            pp.create_bus(
                self.net, name=self.buslist['name'][i], vn_kv=self.buslist['vn_kv'][i])

    def create_lines(self):
        for k in range(len(self.linesmat)):
            for j in range(len(self.linesmat)):
                if self.linesmat[k, j] != 0:
                    r, x, c, i = self.linesparams
                    pp.create_line_from_parameters(
                        self.net, from_bus=k, to_bus=j, length_km=self.linesmat[k, j], r_ohm_per_km=r, x_ohm_per_km=x, c_nf_per_km=c, max_i_ka=i)

    def create_loads(self):
        for i in range(len(self.loads['name'])):
            pp.create_load(self.net, name=self.loads['name'][i],
                           bus=self.loads['bus'][i], p_mw=self.loads['p_mw'][i],
                           q_mvar=self.loads['q_mvar'][i])

    def create_gens(self):
        for i in range(len(self.gens['name'])):
            pp.create_gen(self.net, name=self.gens['name'][i],
                          bus=self.gens['bus'][i], p_mw=self.gens['p_mw'][i])

    def create_extgrid(self):
        for i in range(len(self.extgrid['bus'])):
            pp.create_ext_grid(self.net, bus=self.extgrid['bus'][i])

    def create_shunts(self):
        for i in range(len(self.shunts['name'])):
            pp.create_shunt(self.net, name=self.shunts['name'][i],
                            bus=self.shunts['bus'][i], p_mw=self.shunts['p_mw'][i],
                            q_mvar=self.shunts['q_mvar'][i])

    def run_load_flow(self):
        pp.runpp(self.net, run_control=True)

    def get_results(self):
        return self.net.res_bus

    def get_net(self):
        return self.net
