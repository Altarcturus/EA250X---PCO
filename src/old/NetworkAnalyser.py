import logging
import numpy as np
import pandas as pd
import random as rd
import networkx as nx
import matplotlib.pyplot as plt

from typing import Dict, Union, Optional, List, Set
from Network import ObfNetwork, ElementType, ObserverInterface
from SimUtils import normalize, minkowski

logger = logging.getLogger('Logger')


class NetworkAnalyser(ObserverInterface):

    _init_ctrs: Dict[str, pd.DataFrame]
    _net: ObfNetwork
    _base_nodes: Set[str]

    def __init__(self, net: ObfNetwork, base_nodes: Set[str] = set()) -> None:
        self._net = net
        self._net.register_observer(self)
        self._base_nodes = base_nodes
        self._init_ctrs = self._calc_ctrs()
        self._cache_ctrs = None

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        return df.div(df.sum(axis=0), axis=1).abs().round(3)

    def calc_ctrs_dist(self) -> Dict[str, float]:
        distances = {}

        # Distance is calculated only on the base nodes of the topology.
        node_ctrs = self._init_ctrs['NODE']
        base_fctrs = node_ctrs.loc[node_ctrs.index.isin(self._base_nodes)]
        curr_ctrs = self._calc_ctrs()['NODE']
        curr_fctrs = curr_ctrs.loc[curr_ctrs.index.isin(self._base_nodes)]

        for c in base_fctrs.columns:
            distances[c] = minkowski(base_fctrs[c], curr_fctrs[c])
        return distances

    @property
    def centralities(self):
        if self._cache_ctrs is None:
            self._cache_ctrs = self._calc_ctrs()
        return self._cache_ctrs

    def reset_cache(self) -> None:
        logger.debug('Reset cache.')
        self._cache_ctrs = None

    def _calc_ctrs(self) -> Dict[str, pd.DataFrame]:
        subgraph, isolated = self._net.split_isolated()
        ctrs = {
            'NODE': self._node_ctrs(subgraph, isolated),
            'EDGE': self._edge_ctrs(subgraph, isolated)
        }
        return ctrs

    def _node_ctrs(self, graph, isolated) -> pd.DataFrame:
        # TODO WORK ON CENTRALITIES !!!

        ctrs_dict = {}
        nodes_list, A_matrix = self._admittance_matrix(graph)

        try:
            ctrs_dict['NCF_Betweenness_Z'] = nx.current_flow_betweenness_centrality(
                graph, weight='Z', dtype=complex
            )
            ctrs_dict['NCF_Betweenness'] = self._cfb_centrality(
                nodes_list, A_matrix
            )
            ctrs_dict['NSP_Betweenness'] = nx.betweenness_centrality(
                graph, weight='Yabs'
            )

            ctrs_dict['NCF_Closeness'] = nx.current_flow_closeness_centrality(
                graph, weight='Z', dtype=complex
            )
            ctrs_dict['NSP_Closeness'] = nx.closeness_centrality(
                graph, distance='Zabs'
            )
            # ctrs_dict['Information'] = nx.information_centrality(
            #     graph, weight='Z', dtype=complex
            # )

            ctrs_dict['NTV_Closeness'] = self._thevenin_closeness(
                nodes_list, A_matrix
            )
            ctrs_dict['NCF_Laplacian'] = self._node_laplacian_centrality(
                nodes_list, A_matrix
            )
            ctrs_dict['NNX_Laplacian'] = nx.laplacian_centrality(
                graph, weight='Zabs'
            )
        except Exception as e:
            print(self._net.connectivity_check(self._base_nodes))
            print(nx.degree(self._net.active_graph))
            nx.draw(graph, with_labels=True)
            plt.show()
            raise e

        ctrs_df = pd.DataFrame(ctrs_dict, index=pd.Index(graph.nodes))
        for iso in isolated:
            ctrs_df.loc[iso] = [0.0 for _ in range(len(ctrs_df.columns))]
        # ctrs_df['mean'] = ctrs_df.mean(axis=1)
        ctrs_df = self._normalize(ctrs_df)
        return ctrs_df

    def _edge_ctrs(self, graph: nx.Graph, isolated: Set[str]) -> pd.DataFrame:
        ctrs_dict = {}

        ctrs_dict['ECF_Betweenness'] = nx.edge_current_flow_betweenness_centrality(
            graph, weight='Z', dtype=complex)

        ctrs_dict['Laplacian'] = self._edge_laplacian_centrality(graph)

        ctrs_df = pd.DataFrame(ctrs_dict, index=pd.Index(graph.edges))
        for iso in isolated:
            ctrs_df.loc[iso] = [0.0 for _ in range(len(ctrs_df.columns))]
        # ctrs_df['mean'] = ctrs_df.mean(axis=1)
        ctrs_df = self._normalize(ctrs_df)
        return ctrs_df

    def _admittance_matrix(self, graph: nx.Graph) -> tuple[list, np.ndarray]:
        nodes = sorted(list(graph.nodes))
        N = len(nodes)
        Y_matrix = np.zeros((N, N), dtype=complex)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    Y_matrix[i, i] = sum(
                        data['Y'] for _, _, data in graph.edges(ni, data=True))
                else:
                    # Off-diagonals: negative admittance between ni and nj
                    if graph.has_edge(ni, nj):
                        Y_matrix[i, j] = -graph[ni][nj]['Y']
                    else:
                        Y_matrix[i, j] = complex(0.0, 0.0)
        return nodes, Y_matrix

    def _thevenin_closeness(self, nodes_list: List[str], Y_matrix: np.ndarray) -> Dict:
        """
            Calculate the Z-bus matrix of the net to use it as shortest distance between two nodes of the graph for closeness computation
        """

        Zbus = np.linalg.pinv(Y_matrix)
        tv_cls = (len(Zbus)-1)/(np.abs(np.sum(Zbus, axis=0)))

        tv_cls_dict = {}
        for nidx in range(len(nodes_list)):
            tv_cls_dict[nodes_list[nidx]] = tv_cls[nidx]
        return tv_cls_dict

    def _node_laplacian_centrality(self, nodes_list: List[str], lap_matrix: np.ndarray) -> Dict:
        full_energy = np.sum(lap_matrix**2)
        lap_ctrs_dict = {}

        for i, node in enumerate(nodes_list):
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
            lap_ctrs_dict[node] = lapl_cent

        return lap_ctrs_dict

    def _cfb_centrality(self, nodes_list: List[str], Y_matrix: np.ndarray) -> Dict:
        Zbus = np.linalg.pinv(Y_matrix)
        betweenness = dict.fromkeys(nodes_list, 0.0)
        n = len(nodes_list)
        for s in range(n):
            for t in range(s + 1, n):
                for v in range(n):
                    if v == s or v == t:
                        continue
                    c = abs(Zbus[s, v] + Zbus[v, t] - Zbus[s, t] - Zbus[v, v])
                    betweenness[nodes_list[v]] += c
        return betweenness

    def _edge_laplacian_centrality(self, graph: nx.Graph) -> pd.Series:
        edges_list = sorted(list(graph.edges))
        nodes_list, lap_matrix = self._admittance_matrix(graph)
        full_energy = np.sum(lap_matrix**2)
        laplace_centralities_dict = pd.Series(
            dtype=complex, index=pd.Index(edges_list))

        for i, edge in enumerate(edges_list):
            A_2 = lap_matrix.copy()
            idx1 = nodes_list.index(edge[0])
            idx2 = nodes_list.index(edge[1])
            A_2[idx1][idx2] = 0
            A_2[idx2][idx1] = 0
            A_2[idx1][idx1] -= sum(
                data['Y'] for _, _, data in graph.edges(edge[0], data=True))
            A_2[idx2][idx2] -= sum(
                data['Y'] for _, _, data in graph.edges(edge[1], data=True))

            new_energy = np.sum(A_2**2)
            lapl_cent = (full_energy - new_energy) / full_energy
            laplace_centralities_dict.loc[edge] = lapl_cent

        return laplace_centralities_dict

    def select_nodes(self, qtile: float = 0.5, side: str = 'LOWER', nb: int = 0) -> List[str]:
        """
            Analyse the topology to select a number of nodes that fulfill the requirements
        """

        avg_kpis = self._calc_ctrs()['NODE'].mean(axis=1)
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

    def choose_topo_flips(self, nb_flips: int = 1) -> Dict[ElementType, Set[str]]:
        """
            Choose a list of topological elements to flip, i.e. connect if disconnected or the opposite.
            The flips must keep the network's connectivity.
            To do so, select nodes in the network through centralities, and flip random edges around them.
        """

        while True:
            chosen_dict = {k: set() for k in ElementType}
            for _ in range(nb_flips):
                while True:
                    sub_id = self.select_nodes(nb=1)[0]
                    tmp = self._substation_elts(sub_id, False)
                    if (tmp not in list(chosen_dict.items())) and (tmp is not None):
                        break
                chosen_dict[tmp[0]].add(tmp[1])
            if self._check_flips(chosen_dict):
                return chosen_dict

    def choose_noise_flips(self, nb_flips: int = 1) -> Dict[ElementType, Set[str]]:
        chosen = {k: set() for k in ElementType}
        for _ in range(nb_flips):
            vl_id = self.select_nodes(qtile=0.8, nb=1)[0]
            new_choice = self._substation_elts(vl_id, True)
            if new_choice is not None:
                chosen[new_choice[0]].add(new_choice[1])
        return chosen

    def _substation_elts(self, sub_id: str, connected_only: bool) -> Union[tuple[ElementType, str], None]:
        """
            Get all the elements that are existing at the specified voltage level.
            If connected_only is True, only get the energised elements.
        """

        # elts_to_select = ['line', 'load']
        res = {k: set() for k in ElementType}
        vl_ids: pd.DataFrame = self._net.net_method('get_voltage_levels')()
        filtered_vl = vl_ids[vl_ids['substation_id'] == sub_id].index.to_list()

        for etype in ElementType:
            df: pd.DataFrame = self._net.net_method(
                f'get_{etype.value}s')().copy()
            vl_cols = df.columns[df.columns.str.startswith('voltage_level')]
            mask = (df[vl_cols].isin(filtered_vl)).any(axis=1)
            if connected_only:
                connected_cols = df.columns[df.columns.str.startswith(
                    'connected')]
                mask = mask & df[connected_cols].all(axis=1)
            res[etype].update(df.index[mask].unique())
        all_elts = [(k, v) for k, values in res.items() for v in values]
        return rd.choice(all_elts) if len(all_elts) > 0 else None

    def _check_flips(self, elts: Dict[ElementType, Set[str]]) -> bool:
        current_var = self._net.net_method('get_working_variant_id')()
        self._net.clone_variant(current_var, 'Flips_Check')
        self._net.flip(elts)
        # for elt_name, elt_list in elts.items():
        #     self.net.flip(elt_name, elt_list)
        res = self._net.connectivity_check(self._base_nodes)
        self._net.remove_variant('Flips_Check', current_var)
        return res


if __name__ == '__main__':
    network = ObfNetwork.load('data/CIGRE_LV_3.zip', 'CIGRE')
    analyser = NetworkAnalyser(network)
    res = analyser._calc_ctrs()['NODE']
    res['mean'] = res.mean(axis=1)
    print(res)
    plt.plot(res)
    plt.show()
