import numpy as np
import pandas as pd
import networkx as nx
import pypowsybl.network as nw
import matplotlib.pyplot as plt

from SimUtils import normalize, minkowski, load_network


class ScenarioGraph:
    def __init__(self, net: nw.Network) -> None:
        self.merges = {}
        self.graph = self._create_graph(net)
        self.node_ctrs = self._node_ctrs()
        self.edge_ctrs = self._edge_ctrs()

    def __str__(self) -> str:
        nx.draw(self.graph, with_labels=True)
        plt.show()
        return str(self.node_ctrs)

    def get_centralities(self, cat: str, name: str):
        if cat == 'NODE':
            return self.node_ctrs[name]
        elif cat == 'EDGE':
            return self.edge_ctrs[name]
        else:
            raise ValueError(
                f"{cat} is not recognized as a type of centrality")

    def distance(self, cat: str, name: str, bus_list: list[str], other: "ScenarioGraph") -> float:
        if cat == 'NODE':
            vl_list = list(map(lambda x: self.merges.get(x, x), bus_list))
            own_filtered_ctrs = self.get_centralities(cat, name)
            own_filtered_ctrs = own_filtered_ctrs[~own_filtered_ctrs.index.isin(
                vl_list)]
            other_filtered_ctrs = other.get_centralities(
                cat, name)
            other_filtered_ctrs = other_filtered_ctrs[~other_filtered_ctrs.index.isin(
                vl_list)]
            res = minkowski(own_filtered_ctrs, other_filtered_ctrs, p=2)
            return res
        else:
            return minkowski(self.get_centralities(cat, name), other.get_centralities(cat, name), p=2)

    def choose_topo_flips(self, net, nb_flips: int = 1) -> list[str]:
        """
            Choose a list of topological elements to flip, i.e. connect if disconnected or the opposite.
            The flips must keep the network's connectivity.
        """

        # print(f"Flipping {nb_flips} elts (topo).")
        while True:
            chosen = set()
            for _ in range(nb_flips):
                while True:
                    vl_id = self.select_node(nb=1)[0]
                    tmp = self._substation_elts(net, vl_id, False)
                    if (tmp not in chosen) and (tmp is not None):
                        break
                chosen.add(tmp)
            chosen_list = list(chosen)
            if self._check_flips(net, chosen_list):
                return chosen_list

    def choose_topo_line_flips(self, net, nb_flips):
        while True:
            chosen = set()
            for _ in range(nb_flips):
                while True:
                    line = self.select_edge(nb=1)[0]
                    # tmp = self._substation_elts(net, vl_id, False)
                    if (line not in chosen) and (line is not None):
                        break
                chosen.add(line)
            chosen_list = list(chosen)
            if self._check_flips(net, chosen_list):
                return chosen_list

    def choose_noise_flips(self, net, nb_flips: int = 1) -> list[str]:
        # print(f"Flipping {nb_flips} elts (noise).")
        chosen = []
        for _ in range(nb_flips):
            vl_id = self.select_node(qtile=0.8, nb=1)[0]
            new_choice = self._substation_elts(net, vl_id, True)
            if new_choice is not None:
                chosen.append(new_choice)
        return chosen

    def select_node(self, qtile: float = 0.5, side: str = 'LOWER', nb: int = 0) -> list[str]:
        """
            Analyse the topology to select a node that fulfills the requirements
        """
        avg_kpis = self.node_ctrs.mean(axis=1)
        cutoff = avg_kpis.quantile(q=qtile)

        if side == 'LOWER':
            sel_node = avg_kpis[avg_kpis <= cutoff]
        elif side == 'UPPER':
            sel_node = avg_kpis[avg_kpis >= cutoff]
        else:
            raise ValueError(
                f"{side} is not a recognised option for the side parameter")

        if nb > 0 and nb <= len(sel_node):
            return sel_node.sample(nb, replace=False).index.to_list()
        else:
            return sel_node.index.to_list()

    def select_edge(self, qtile: float = 0.5, side: str = 'LOWER', nb: int = 1) -> list[tuple[str, str]]:
        avg_kpis = self.edge_ctrs['mean']
        cutoff = avg_kpis.quantile(q=qtile)

        if side == 'LOWER':
            sel_edge = avg_kpis[avg_kpis <= cutoff]
        elif side == 'UPPER':
            sel_edge = avg_kpis[avg_kpis >= cutoff]
        else:
            raise ValueError(
                f"{side} is not a recognised option for the side parameter")

        if nb > 0 and nb <= len(sel_edge):
            return sel_edge.sample(nb, replace=False).index.to_list()
        else:
            return sel_edge.index.to_list()

    def _substation_elts(self, net, vl_id: str, connected_only: bool) -> str | None:
        """
            Get all the elements that are existing at the specified voltage level.
            If connected_only is True, only get the energised elements.
        """

        res = []
        elts_to_select = ['line']
        for elt_name in elts_to_select:
            df: pd.DataFrame = getattr(net, f"get_{elt_name}s")()
            vl_cols = df.columns[df.columns.str.startswith('voltage_level')]
            mask = (df[vl_cols] == vl_id).any(axis=1)
            if connected_only:
                connected_cols = df.columns[df.columns.str.startswith(
                    'connected')]
                mask = mask & df[connected_cols].all(axis=1)
            res.extend(df.index[mask].unique())
        return np.random.choice(res) if len(res) > 0 else None

    def _check_flips(self, net, elts_id: list[str]) -> bool:
        """
            Checks that a list of flips guarantees the network's connectivity
        """

        new_topo = self.graph.copy()
        elt_data = net.get_lines().loc[elts_id]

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

    def _create_graph(self, net: nw.Network) -> nx.Graph:
        """
            Create a graph representing the net's topology: 
             - vertices are voltage levels
             - connected lines are edges
            Merges all voltage levels separated only by transformers
        """
        graph = nx.Graph()

        # Adding substations as vertices
        net_sub = net.get_substations().copy()
        graph.add_nodes_from(net_sub.index)

        # Keeping only connected lines
        net_lines = net.get_lines().copy()
        connected_lines = net_lines.loc[net_lines['connected1']
                                        & net_lines['connected2']]

        # Line weights are impedances
        connected_lines['z'] = connected_lines['r'] + 1j * connected_lines['x']
        connected_lines['y'] = 1 / connected_lines['z']

        # Adding lines as edges
        edges = []
        net_vl = net.get_voltage_levels().copy()
        for _, row in connected_lines.iterrows():
            sub1 = net_vl.loc[row['voltage_level1_id'], 'substation_id']
            sub2 = net_vl.loc[row['voltage_level2_id'], 'substation_id']
            edges.append((sub1, sub2, {'z': row['z'], 'y': row['y']}))
        graph.add_edges_from(edges)

        # # Merging vertices for the trafos, since there is no line between the two sides
        # net_trafos = net.get_2_windings_transformers()
        # for b1, b2 in zip(net_trafos['voltage_level1_id'], net_trafos['voltage_level2_id']):
        #     graph = nx.contracted_nodes(
        #         graph, b1, b2, self_loops=False)
        #     self.merges[b2] = b1

        return graph

    def _node_ctrs(self) -> pd.DataFrame:
        ctrs_dict = {}
        node_ids = pd.Index(self.graph.nodes)

        btw_raw = nx.current_flow_betweenness_centrality(
            self.graph, weight='z', dtype=complex)
        ctrs_dict['CF_Betweenness'] = normalize(pd.Series(btw_raw)).to_dict()

        # lap_raw = nx.laplacian_centrality(self.topology, weight='y')
        # centralities['Laplacian'] = normalize(pd.Series(lap_raw)).to_dict()
        A_matrix = self._admittance_matrix()
        ctrs_dict['Laplacian'] = self._node_laplacian_centrality(A_matrix)

        ctrs_dict['TV_Closeness'] = self._thevenin_closeness()
        cf_cls_raw = nx.current_flow_closeness_centrality(
            self.graph, weight='z', dtype=complex)
        ctrs_dict['CF_Closeness'] = normalize(pd.Series(cf_cls_raw)).to_dict()

        ctrs_df = pd.DataFrame(ctrs_dict, index=node_ids)
        ctrs_df['mean'] = ctrs_df.mean(axis=1)
        return ctrs_df

    def _edge_ctrs(self):
        ctrs_dict = {}
        edge_ids = pd.Index(self.graph.edges)

        btw_raw = nx.edge_current_flow_betweenness_centrality(
            self.graph, weight='z', dtype=complex, solver='lu')
        sorted_btw_raw = {tuple(sorted(k)): v for k, v in btw_raw.items()}
        ctrs_dict['CF_Betweenness'] = normalize(
            pd.Series(sorted_btw_raw)).to_dict()

        A_matrix = self._admittance_matrix()
        ctrs_dict['Laplacian'] = self._edge_laplacian_centrality(A_matrix)

        ctrs_df = pd.DataFrame(ctrs_dict, index=edge_ids)
        ctrs_df['mean'] = ctrs_df.mean(axis=1)
        return ctrs_df

    def _admittance_matrix(self) -> np.ndarray:
        nodes = sorted(list(self.graph.nodes))
        N = len(nodes)
        Y_matrix = np.zeros((N, N), dtype=complex)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    Y_matrix[i, i] = sum(
                        data['y'] for _, _, data in self.graph.edges(ni, data=True))
                else:
                    # Off-diagonals: negative admittance between ni and nj
                    if self.graph.has_edge(ni, nj):
                        Y_matrix[i, j] = -self.graph[ni][nj]['y']
                    else:
                        Y_matrix[i, j] = complex(0.0, 0.0)
        return Y_matrix

    def laplacian_matrix(self):
        nodes = sorted(list(self.graph.nodes))
        N = len(nodes)
        A_matrix = np.zeros((N, N), dtype=int)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    A_matrix[i, i] = sum(1 for _, _ in self.graph.edges(ni))
                else:
                    # Off-diagonals: negative admittance between ni and nj
                    if self.graph.has_edge(ni, nj):
                        A_matrix[i, j] = -1
                    else:
                        A_matrix[i, j] = 0
        return A_matrix

    def _thevenin_closeness(self) -> dict:
        """
            Calculate the Z-bus matrix of the net to use it as shortest distance between two nodes of the graph for closeness computation
        """

        nodes = sorted(list(self.graph.nodes))
        N = len(nodes)
        Y_matrix = np.zeros((N, N), dtype=complex)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    Y_matrix[i, i] = sum(
                        data['y'] for _, _, data in self.graph.edges(ni, data=True))
                else:
                    # Off-diagonals: negative sum of admittances between ni and nj
                    if self.graph.has_edge(ni, nj):
                        Y_matrix[i, j] = -self.graph[ni][nj]['y']
                    else:
                        Y_matrix[i, j] = 0

        Zth_matrix = np.linalg.pinv(Y_matrix)
        Zth_df = pd.DataFrame(np.abs(Zth_matrix), index=nodes, columns=nodes)
        C_raw = (N-1)/Zth_df.sum()
        return normalize(C_raw).to_dict()

    def _node_laplacian_centrality(self, lap_matrix: np.ndarray) -> dict:
        nodes = sorted(list(self.graph.nodes))
        full_energy = np.sum(lap_matrix**2)
        laplace_centralities_dict = pd.Series(
            dtype=complex, index=pd.Index(nodes))

        for i, node in enumerate(nodes):
            # remove row and col i from lap_matrix
            all_but_i = list(np.arange(lap_matrix.shape[0]))
            all_but_i.remove(i)
            A_2 = lap_matrix[all_but_i, :][:, all_but_i]

            # Adjust diagonal for removed row
            new_diag = lap_matrix.diagonal() - abs(lap_matrix[:, i])
            np.fill_diagonal(A_2, new_diag[all_but_i])

            if len(all_but_i) > 0:  # catches degenerate case of single node
                new_energy = np.sum(A_2**2)
            else:
                new_energy = 0.0

            lapl_cent = (full_energy - new_energy) / full_energy
            laplace_centralities_dict.loc[node] = lapl_cent

        return normalize(laplace_centralities_dict).to_dict()

    def _edge_laplacian_centrality(self, lap_matrix: np.ndarray):
        edges = sorted(list(self.graph.edges))
        nodes = sorted(list(self.graph.nodes))
        full_energy = np.sum(lap_matrix**2)
        laplace_centralities_dict = pd.Series(
            dtype=complex, index=pd.Index(edges))

        for i, edge in enumerate(edges):
            A_2 = lap_matrix.copy()
            idx1 = nodes.index(edge[0])
            idx2 = nodes.index(edge[1])
            A_2[idx1][idx2] = 0
            A_2[idx2][idx1] = 0
            A_2[idx1][idx1] -= sum(
                data['y'] for _, _, data in self.graph.edges(edge[0], data=True))
            A_2[idx2][idx2] -= sum(
                data['y'] for _, _, data in self.graph.edges(edge[1], data=True))

            new_energy = np.sum(A_2**2)
            lapl_cent = (full_energy - new_energy) / full_energy
            laplace_centralities_dict.loc[edge] = lapl_cent

        return normalize(laplace_centralities_dict).to_dict()


if __name__ == '__main__':
    net = load_network('data/CIGRE_LV_3.zip', 'CIGRE')
    centralities = pd.DataFrame()
    sgraph = ScenarioGraph(net)
    print(sgraph)
    print(sgraph.select_edge(0.5, 'LOWER', 2))
    # A_matrix = sgraph.laplacian_matrix()
    # # print(A_matrix)
    # centralities['Laplacian'] = sgraph._node_laplacian_centrality(A_matrix)
    # centralities['Thevenin'] = sgraph._thevenin_closeness()

    # btw_raw = nx.betweenness_centrality(sgraph.graph, weight='z_mod')
    # centralities['Betweenness'] = normalize(pd.Series(btw_raw)).to_dict()

    # centralities['mean'] = centralities.mean(axis=1)

    # # print(centralities.sort_values(by='mean'))

    # edge_ctrs = nx.edge_betweenness_centrality(sgraph.graph, weight='z_mod')
    # # print(edge_ctrs)

    # print(sgraph._edge_ctrs().sort_values('mean'))
