import pandas as pd
import numpy as np
import networkx as nx
import pypowsybl.network as nw


class TopologyGraph:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.merges = {}
        self.topology = self.graph_from_net(net)

    def graph_from_net(self, net: nw.Network) -> nx.Graph:
        """
            Create a graph representing the net's topology: 
             - vertices are voltage levels
             - connected lines are edges
            Merges all voltage levels separated only by transformers
        """

        topo_graph = nx.Graph()

        # Adding voltage_levels as vertices
        net_vl: pd.DataFrame = net.get_voltage_levels()
        topo_graph.add_nodes_from(net_vl.index)

        # Connected lines become edges
        net_lines: pd.DataFrame = net.get_lines()
        connected_lines = net_lines.loc[net_lines['connected1']
                                        & net_lines['connected2']]
        edges = list(
            zip(connected_lines['voltage_level1_id'], connected_lines['voltage_level2_id']))
        topo_graph.add_edges_from(edges)

        # Merging vertices for the trafos, since there is no line between the two sides
        net_trafos = net.get_2_windings_transformers()
        for b1, b2 in zip(net_trafos['voltage_level1_id'], net_trafos['voltage_level2_id']):
            topo_graph = nx.contracted_nodes(
                topo_graph, b1, b2, self_loops=False)
            self.merges[b2] = b1

        return topo_graph

    def get_graph(self):
        return self.topology

    def draw(self):
        nx.draw(self.topology, with_labels=True)

    def choose_topo_flips(self, nb_flips: int) -> list[str]:
        """
            Choose a list of topological elements to flip, i.e. connect if disconnected or the opposite.
            The flips must keep the network's connectivity.
        """

        while True:
            chosen = set()
            for _ in range(nb_flips):
                while True:
                    vl_id = self._analyse_topo()
                    tmp = self._substation_elts(vl_id, False)
                    if tmp not in chosen:
                        break
                chosen.add(tmp)
            chosen_list = list(chosen)
            if self._check_flips(chosen_list):
                return chosen_list

    def choose_noise_flips(self, nb_flips: int = 1) -> list[str]:
        chosen = []
        for _ in range(nb_flips):
            vl_id = self._analyse_topo()
            chosen.append(self._substation_elts(vl_id, True))
        return chosen

    def _analyse_topo(self) -> str:
        """
            Analyse the topology to select a voltage level that fulfills the requirements
        """

        # TODO: fine tune the method using centralities to determine the best voltage level to target.

        # Returns a VL with low centrality that can be used to apply changes
        btw_ctrs = nx.betweenness_centrality(self.topology)
        cls_ctrs = nx.closeness_centrality(self.topology)
        # egv_ctrs = nx.eigenvector_centrality(self.topology)
        deg_ctrs = nx.degree_centrality(self.topology)

        agg_ctrs = {}
        centralities = [btw_ctrs, cls_ctrs, deg_ctrs]
        for vl_id in btw_ctrs.keys():
            values = [d[vl_id] for d in centralities]
            agg_ctrs[vl_id] = np.mean(values)

        candidates = sorted(agg_ctrs, key=agg_ctrs.get)  # type: ignore
        return np.random.choice(candidates[:-10])

    def _substation_elts(self, vl_id: str, connected_only: bool) -> str:
        """
            Get all the elements that are existing at the specified voltage level.
            If connected_only is True, only get the energised elements.
        """

        res = []
        elts_to_select = ['line']
        for elt_name in elts_to_select:
            df: pd.DataFrame = getattr(self.net, f"get_{elt_name}s")()
            vl_cols = df.columns[df.columns.str.startswith('voltage_level')]
            mask = (df[vl_cols] == vl_id).any(axis=1)
            if connected_only:
                connected_cols = df.columns[df.columns.str.startswith(
                    'connected')]
                mask = mask & df[connected_cols].all(axis=1)
            res.extend(df.index[mask].unique())
        return np.random.choice(res)

    def _check_flips(self, elts_id: list[str]) -> bool:
        """
            Checks that a list of flips guarantees the network's connectivity
        """

        new_topo = self.topology.copy()
        elt_data = self.net.get_lines().loc[elts_id]

        for elt_id in elts_id:
            row = elt_data.loc[elt_id]
            is_connected = bool(row['connected1'] and row['connected2'])
            vl1_id = str(row['voltage_level1_id'])
            vl2_id = str(row['voltage_level2_id'])

            merged1_id = self.merges.get(vl1_id, vl1_id)
            merged2_id = self.merges.get(vl2_id, vl2_id)

            if new_topo.has_node(merged1_id) and new_topo.has_node(merged2_id):
                node1, node2 = merged1_id, merged2_id
            else:
                raise KeyError(
                    f"Voltage Levels missing: {vl1_id}, {vl2_id}, {merged1_id}, {merged2_id}"
                )

            if is_connected:
                new_topo.remove_edge(node1, node2)
            else:
                new_topo.add_edge(node1, node2)

        return nx.is_connected(new_topo)

    def _create_fake_line(self, vl_id):
        # TODO: Create a function to determine a list of fake lines from this voltage level
        pass
