import logging
import numpy as np
import pandas as pd
import networkx as nx
import pypowsybl.loadflow as lf

from functools import partial
from abstract.DistanceMeasuring import DMU
from typing import Callable, Dict, List, Optional, Set
from entity.ObfNetwork import ObfNetwork, ElementType, NetAction

logger = logging.getLogger('Logger')


class CapacityMeasuringUnit(DMU[pd.Series]):
    """Measuring unit for capacity distances in the network.

    This class calculates capacity distances based on load flow analysis
    for test buses in the obfuscated network.

    Attributes:
        net (ObfNetwork): The obfuscated network.
        _p (float): Active power in MW.
        _q (float): Reactive power in MVAr.
        _max_dist (float): Maximum distance.
        _test_buses (Set[str]): Set of test buses.
    """

    # Public
    net: ObfNetwork

    # Private
    _p: float
    _q: float
    _max_dist: float
    _test_buses: Set[str]

    def __init__(self, net: ObfNetwork, test_buses: Set[str], p_mw: float, q_mvar: float, max_dist: float) -> None:
        """Initialize the CapacityMeasuringUnit.

        Args:
            net (ObfNetwork): The obfuscated network.
            test_buses (Set[str]): Set of test buses.
            p_mw (float): Active power in MW.
            q_mvar (float): Reactive power in MVAr.
            max_dist (float): Maximum distance.
        """
        self.net = net
        self._p = p_mw
        self._q = q_mvar
        self._max_dist = max_dist
        self._test_buses = test_buses

        super().__init__()

    @property
    def distance(self):
        """Calculate the capacity distance.

        Returns:
            Dict[str, float]: Dictionary with 'Capacity_Distance' key.
        """
        try:
            return {'Capacity_Distance': self.minkowski(
                self._init_vals.sort_index(),
                self.magnitude.sort_index(),
                p=1
            )}
        except AttributeError as e:
            # If _curr_vals is not yet defined, we just have the max_dist
            logger.info('Returning max_dist')
            return {'Capacity_Distance': self._max_dist}

    def _calculate(self) -> pd.Series:
        """Calculate the capacity results for each test bus.

        Performs load flow analysis by adding test loads to buses and checking convergence.

        Returns:
            pd.Series: Series with bus IDs as index and convergence (1/0) as values.
        """

        # If _init_vals is not yet defined, tmp_res is just an empty Series
        try:
            tmp_res = self._init_vals.copy()
        except AttributeError:
            tmp_res = pd.Series(index=pd.Index([], dtype=str))

        obf_variant = self.net.net_method('get_working_variant_id')()
        bus_data = self.net.net_method('get_buses')()

        for bus_id in self._test_buses:
            self.net.clone_variant(obf_variant, f'CapCal_{bus_id}')
            # Create the fake capacity test load
            real_bus_id = self.net.get_real_bus_id(bus_id)
            cap_load_id = f'LD{real_bus_id}_C'
            cap_load_df = pd.DataFrame({
                'voltage_level_id': bus_data.loc[bus_id].voltage_level_id,
                'bus_id': real_bus_id,
                'p0': self._p,
                'q0': self._q},
                index=pd.Index([cap_load_id]))

            # Add the load and run a loadflow
            self.net.create_loads(cap_load_df)
            lf_result = lf.run_ac(self.net.net)[0]
            tmp_res[real_bus_id] = int(
                lf_result.status == lf.ComponentStatus.CONVERGED)
            self.net.modify(
                {ElementType.LOAD: {cap_load_id}},
                NetAction.REMOVE
            )
            self.net.remove_variant(f'CapCal_{bus_id}', obf_variant)

            # If the results are already too bad, break to gain time. Pass if _init_vals is not defined yet.
            try:
                if self.minkowski(self._init_vals, tmp_res, p=1) > self._max_dist:
                    break
            except AttributeError:
                pass

        return tmp_res


class CentralityMeasuringUnit(DMU[pd.DataFrame]):
    """Measuring unit for centrality metrics in the network.

    This class calculates various centrality measures for nodes in the network graph.

    Attributes:
        net (ObfNetwork): The obfuscated network.
        _base_nodes (Set[str]): Base nodes for centrality calculation.
        _selected_ctrs (List[str]): Selected centrality measures.
        _node_ctrs_map (Dict[str, Callable]): Mapping of centrality names to functions.
    """

    # Public
    net: ObfNetwork

    # Private
    _base_nodes: Set[str]
    _selected_ctrs: List[str]
    _node_ctrs_map: Dict[str, Callable[[nx.Graph], Dict[str, float]]]

    def __init__(self, net: ObfNetwork, base_nodes: Set[str] = set(), ctrs_list: Optional[List[str]] = None) -> None:
        """Initialize the CentralityMeasuringUnit.

        Args:
            net (ObfNetwork): The obfuscated network.
            base_nodes (Set[str], optional): Base nodes for centrality. Defaults to empty set.
            ctrs_list (Optional[List[str]], optional): List of centrality measures. Defaults to all.
        """
        self._node_ctrs_map = {
            'NXNDC': nx.degree_centrality,
            'NXNBC': partial(nx.betweenness_centrality, weight='Yabs'),
            # 'NXNBC2': partial(nx.betweenness_centrality, weight='Zabs'),
            'NXNCC': partial(nx.closeness_centrality, distance='Yabs'),
            # 'NXNCC2': partial(nx.closeness_centrality, distance='Zabs'),
            # 'NXNLPC': partial(nx.laplacian_centrality, weight='Yabs'),
            'NXNCFBC': partial(nx.current_flow_betweenness_centrality, weight='Zabs'),
            'NXNCFCC': partial(nx.current_flow_closeness_centrality, weight='Zabs'),
            # 'OIC': self._improved_centrality,
            # 'Spectral': self._spectral
            # 'ONTVC': self._node_thevenin_closeness_centrality,
            # 'ONLPC': self._node_laplacian_centrality,
            # 'ONCFBC': self._node_current_flow_betweenness_centrality
        }
        # self._edge_ctrs_map = {
        #     'NXECFBC': partial(nx.edge_current_flow_betweenness_centrality, weight='Z', dtype=complex),
        #     'OELPC': self._edge_laplacian_centrality
        # }

        self.net = net
        self._base_nodes = base_nodes
        self._selected_ctrs = ctrs_list or list(self._node_ctrs_map.keys())

        super().__init__()

    @property
    def distance(self) -> Dict[str, float]:
        """Calculate centrality distances.

        Returns:
            Dict[str, float]: Dictionary with centrality distances and average.
        """
        distances = {'Avg_ctrs_dist': 0.0}
        init_fctrs = self._init_vals.loc[
            self._init_vals.index.isin(self._base_nodes)]
        curr_fctrs = self.magnitude.loc[
            self.magnitude.index.isin(self._base_nodes)]

        for c in init_fctrs.columns:
            distances[c] = self.minkowski(
                init_fctrs[c].sort_index(),
                curr_fctrs[c].sort_index()
            )

        distances['Avg_ctrs_dist'] = sum(
            v for v in distances.values()) / (len(distances)-1)

        # print(distances)

        return distances

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize the DataFrame by column sums.

        Args:
            df (pd.DataFrame): Input DataFrame.

        Returns:
            pd.DataFrame: Normalized DataFrame.
        """
        return df.div(df.sum(axis=0), axis=1).abs().round(3)

    def _calculate(self) -> pd.DataFrame:
        """Calculate centrality measures for all nodes.

        Returns:
            pd.DataFrame: DataFrame with nodes as index and centralities as columns.
        """
        node_ctrs = pd.DataFrame(
            columns=self._selected_ctrs,
            index=pd.Index(self.net.active_graph.nodes, dtype=str)
        )
        subgraph, _ = self.net.split_isolated()
        for name in self._selected_ctrs:
            values = self._node_ctrs_map[name](subgraph)
            node_ctrs[name] = values
        node_ctrs.fillna(0.0, inplace=True)

        return self._normalize(node_ctrs)

    def _admittance_matrix(self, graph: nx.Graph) -> tuple[list, np.ndarray]:
        nodes = sorted(list(graph.nodes))
        N = len(nodes)
        Y_matrix = np.zeros((N, N), dtype=complex)

        for i, ni in enumerate(nodes):
            for j, nj in enumerate(nodes):
                if i == j:
                    # Diagonal: sum of all admittances connected to node
                    Y_matrix[i, i] = sum(
                        data['Yabs'] for _, _, data in graph.edges(ni, data=True))
                else:
                    # Off-diagonals: negative admittance between ni and nj
                    if graph.has_edge(ni, nj):
                        Y_matrix[i, j] = -graph[ni][nj]['Yabs']
                    else:
                        Y_matrix[i, j] = complex(0.0, 0.0)

        return nodes, Y_matrix

    def _node_thevenin_closeness_centrality(self, graph: nx.Graph) -> Dict[str, float]:
        nodes_list, Y_matrix = self._admittance_matrix(graph)
        Zbus = np.linalg.pinv(Y_matrix)
        tv_cls = (len(Zbus)-1)/(np.abs(np.sum(Zbus, axis=0)))

        tv_cls_dict = {}
        for nidx in range(len(nodes_list)):
            tv_cls_dict[nodes_list[nidx]] = tv_cls[nidx]
        return tv_cls_dict

    def _node_laplacian_centrality(self, graph: nx.Graph) -> Dict[str, float]:
        nodes_list, lap_matrix = self._admittance_matrix(graph)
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

    def _spectral(self, graph: nx.Graph) -> Dict[str, float]:
        nodes_list, lap_matrix = self._admittance_matrix(graph)
        eigvals, _ = np.linalg.eig(lap_matrix)

        spectral_dict = {}
        for nidx in range(len(nodes_list)):
            spectral_dict[nodes_list[nidx]] = eigvals[nidx]

        return spectral_dict

    # def _edge_laplacian_centrality(self, graph: nx.Graph) -> Dict[str, float]:
    #     edges_list = sorted(list(graph.edges))
    #     nodes_list, lap_matrix = self._admittance_matrix(graph)
    #     full_energy = np.sum(lap_matrix**2)
    #     laplace_centralities_dict = {}

    #     for i, edge in enumerate(edges_list):
    #         A_2 = lap_matrix.copy()
    #         idx1 = nodes_list.index(edge[0])
    #         idx2 = nodes_list.index(edge[1])
    #         A_2[idx1][idx2] = 0
    #         A_2[idx2][idx1] = 0
    #         A_2[idx1][idx1] -= sum(
    #             data['Y'] for _, _, data in graph.edges(edge[0], data=True))
    #         A_2[idx2][idx2] -= sum(
    #             data['Y'] for _, _, data in graph.edges(edge[1], data=True))

    #         new_energy = np.sum(A_2**2)
    #         lapl_cent = (full_energy - new_energy) / full_energy
    #         laplace_centralities_dict[edge] = lapl_cent

    #     return laplace_centralities_dict

    def _node_current_flow_betweenness_centrality(self, graph: nx.Graph) -> Dict[str, float]:
        nodes_list, Y_matrix = self._admittance_matrix(graph)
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

    def _improved_centrality(self, graph: nx.Graph) -> Dict[str, float]:
        imp_ctr_dict = {}
        deg_ctr_dict = nx.degree_centrality(graph)
        cls_ctr_dict = nx.closeness_centrality(graph, distance='Yabs')

        for n in sorted(list(graph.nodes)):
            imp_ctr_dict[n] = (
                1/2) * deg_ctr_dict[n] * np.sqrt(cls_ctr_dict[n])
            for m in nx.neighbors(self.net.active_graph, n):
                imp_ctr_dict[n] += (1/2) * deg_ctr_dict[m] * \
                    np.sqrt(cls_ctr_dict[m])

        return imp_ctr_dict


class NoiseMeasuringUnit(DMU[Dict[ElementType, pd.DataFrame]]):
    """Measuring unit for noise parameters in the network.

    This class calculates distances for noise parameters applied to network elements.

    Attributes:
        net (ObfNetwork): The obfuscated network.
        _nparams (pd.DataFrame): Noise parameters DataFrame.
    """

    # Public
    net: ObfNetwork

    # Private
    _nparams: pd.DataFrame

    def __init__(self, net: ObfNetwork, noise_params: pd.DataFrame) -> None:
        """Initialize the NoiseMeasuringUnit.

        Args:
            net (ObfNetwork): The obfuscated network.
            noise_params (pd.DataFrame): Noise parameters.
        """
        self.net = net
        self._nparams = noise_params

        super().__init__()

    @property
    def distance(self) -> Dict[str, float]:
        """Calculate noise distances.

        Returns:
            Dict[str, float]: Dictionary with noise distances and average.
        """
        distances = {'Avg_noise_dist': 0.0}
        for etype, values in self._init_vals.items():
            for arg in values.columns:
                distances[f"{etype.value}_{arg}"] = self.minkowski(
                    self._init_vals[etype][arg].sort_index(),
                    self.magnitude[etype][arg].sort_index()
                )
        distances['Avg_noise_dist'] = sum(
            v for v in distances.values()) / (len(distances)-1)
        return distances

    def _calculate(self) -> Dict[ElementType, pd.DataFrame]:
        """Calculate monitored values for noise parameters.

        Returns:
            Dict[ElementType, pd.DataFrame]: Dictionary of element types to DataFrames.
        """
        monitored_vals = {}
        for elt_name, params in self._nparams.groupby('elt_name'):
            df: pd.DataFrame = self.net.net_method(
                f'get_{elt_name}s')().copy()

            def remove_noise_tag(name: str):
                if name.endswith('_N'):
                    return name[:-2]
                else:
                    return name

            df.index = df.index.map(remove_noise_tag)

            if elt_name != 'line':
                monitored_vals[ElementType(elt_name)] = df[params.arg_name]
            else:
                monitored_vals[ElementType(elt_name)] = df[['r', 'x']]

        return monitored_vals


NoiseMU = NoiseMeasuringUnit
CapacityMU = CapacityMeasuringUnit
CentralityMU = CentralityMeasuringUnit


if __name__ == '__main__':
    network = ObfNetwork.load('data/CIGRE_LV_Last.zip', 'CIGRE')
    buses = set(network.net_method('get_buses')().index)
    test = CapacityMU(network, buses, 0.3, 0.1, 1.0)
    logger.info(test.magnitude)
