import pandas as pd
import numpy as np
import networkx as nx
import pypowsybl.network as nw
import matplotlib.pyplot as plt

from SimUtils import load_network, normalize


class TopologyGraph:
    def __init__(self, net: nw.Network) -> None:
        self.net = net
        self.merges = {}
        self.topology = self.graph_from_net()
        self.centralities = self._analyse_topo()

    def graph_from_net(self) -> nx.Graph:
        """
            Create a graph representing the net's topology: 
             - vertices are voltage levels
             - connected lines are edges
            Merges all voltage levels separated only by transformers
        """

        topo_graph = nx.Graph()

        # Adding voltage_levels as vertices
        net_vl: pd.DataFrame = self.net.get_voltage_levels()
        topo_graph.add_nodes_from(net_vl.index)

        # Keeping only connected lines
        net_lines: pd.DataFrame = self.net.get_lines().copy()
        connected_lines = net_lines.loc[net_lines['connected1']
                                        & net_lines['connected2']]

        # Line weights are impedances
        connected_lines['z'] = connected_lines['r'] + 1j * connected_lines['x']
        connected_lines['y'] = 1 / connected_lines['z']

        # Adding lines as edges
        edges = [(row['voltage_level1_id'], row['voltage_level2_id'],
                  {'z': row['z'], 'y': row['y']}) for _, row in connected_lines.iterrows()]
        topo_graph.add_edges_from(edges)

        # Merging vertices for the trafos, since there is no line between the two sides
        net_trafos = self.net.get_2_windings_transformers()
        for b1, b2 in zip(net_trafos['voltage_level1_id'], net_trafos['voltage_level2_id']):
            topo_graph = nx.contracted_nodes(
                topo_graph, b1, b2, self_loops=False)
            self.merges[b2] = b1

        return topo_graph

    def get_graph(self):
        return self.topology

    def get_centralities(self):
        return self.centralities

    def draw(self):
        nx.draw(self.topology, with_labels=True)
        plt.show()

    def choose_topo_flips(self, nb_flips: int = 1) -> list[str]:
        """
            Choose a list of topological elements to flip, i.e. connect if disconnected or the opposite.
            The flips must keep the network's connectivity.
        """

        # print(f"Flipping {nb_flips} elts (topo).")
        while True:
            chosen = set()
            for _ in range(nb_flips):
                while True:
                    vl_id = self.select_vl(nb=1)[0]
                    tmp = self._substation_elts(vl_id, False)
                    if (tmp not in chosen) and (tmp is not None):
                        break
                chosen.add(tmp)
            chosen_list = list(chosen)
            if self._check_flips(chosen_list):
                return chosen_list

    def choose_noise_flips(self, nb_flips: int = 1) -> list[str]:
        # print(f"Flipping {nb_flips} elts (noise).")
        chosen = []
        for _ in range(nb_flips):
            vl_id = self.select_vl(qtile=0.8, nb=1)[0]
            chosen.append(self._substation_elts(vl_id, True))
        return chosen

    def _analyse_topo(self) -> pd.DataFrame:
        centralities = {}
        node_ids = pd.Index(self.topology.nodes)

        btw_raw = nx.betweenness_centrality(self.topology, weight='r')
        centralities['Betweenness'] = normalize(pd.Series(btw_raw)).to_dict()

        # lap_raw = nx.laplacian_centrality(self.topology, weight='y')
        # centralities['Laplacian'] = normalize(pd.Series(lap_raw)).to_dict()

        centralities['Thevenin_Closeness'] = self._thevenin_closeness()

        return pd.DataFrame(centralities, index=node_ids)

    def select_vl(self, qtile: float = 0.5, nb: int = 0) -> list[str]:
        """
            Analyse the topology to select a voltage level that fulfills the requirements
        """
        avg_kpis = self.centralities.mean(axis=1)
        cutoff = avg_kpis.quantile(q=qtile)
        lower_vl = avg_kpis[avg_kpis <= cutoff]
        if nb > 0 and nb <= len(lower_vl):
            return lower_vl.sample(nb, replace=False).index.to_list()
        else:
            return lower_vl.index.to_list()

    def _substation_elts(self, vl_id: str, connected_only: bool) -> str | None:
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
        return np.random.choice(res) if len(res) > 0 else None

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

    def _thevenin_closeness(self) -> dict:
        """
            Calculate the Z-bus matrix of the net to use it as shortest distance between two nodes of the graph for closeness computation
        """

        nodes = sorted(list(self.topology.nodes))
        N = len(nodes)
        Y_matrix = np.zeros((N, N), dtype=complex)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    Y_matrix[i, i] = sum(
                        data['y'] for _, _, data in self.topology.edges(ni, data=True))
                else:
                    # Off-diagonals: negative sum of admittances between ni and nj
                    if self.topology.has_edge(ni, nj):
                        Y_matrix[i, j] = -self.topology[ni][nj]['y']
                    else:
                        Y_matrix[i, j] = 0

        Zth_matrix = np.linalg.pinv(Y_matrix)
        Zth_df = pd.DataFrame(np.abs(Zth_matrix), index=nodes, columns=nodes)
        C_raw = (N-1)/Zth_df.sum()
        return normalize(C_raw).to_dict()


if __name__ == '__main__':
    net = load_network('data/CIGRE_LV_3.zip', 'CIGRE')
    graph = TopologyGraph(net)
    kpis = graph._analyse_topo()
    kpis['mean'] = kpis.mean(axis=1)
    print(kpis.sort_values('mean'))
