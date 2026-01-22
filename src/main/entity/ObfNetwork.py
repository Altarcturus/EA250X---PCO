import logging
import numpy as np
import pandas as pd
import networkx as nx
import pypowsybl.network as nw
import pypowsybl.loadflow as lf
import matplotlib.pyplot as plt

from enum import Enum
from pathlib import Path
from zipfile import ZipFile
from typing import Any, Union, List, Dict, Set, Tuple
from abstract.DistanceMeasuring import DMU


logger = logging.getLogger('Logger')

# Constants for CIGRE file loading
CIGRE_FILE_NAMES = [
    'Buses.csv',
    'Coords.csv',
    'Gens.csv',
    'Lines.csv',
    'Loads.csv',
    'Substations.csv',
    'Switches.csv',
    'Trafos.csv',
    'VoltageLevels.csv'
]


class ElementType(Enum):
    LINE = 'line'
    LOAD = 'load'
    GENERATOR = 'generator'


class NetAction(Enum):
    CONNECT = 'connect'
    DISCONNECT = 'disconnect'
    REMOVE = 'remove'


class ObfNetwork:
    """
    Class representing the network to be obfuscated.

    This class wraps a pypowsybl network with an updated NetworkX graph for topology.
    It supports observers for measuring changes.

    Attributes:
        _net (nw.Network): The pypowsybl network.
        _graph (Dict[str, nx.Graph]): Dictionary of graphs for each variant.
        _observers (Set[DMU]): Set of observer measuring units.
    """

    _net: nw.Network
    _graph: Dict[str, nx.Graph]
    _observers: Set[DMU]

    def __init__(self, net: nw.Network) -> None:
        """Initialize the ObfNetwork.

        Args:
            net (nw.Network): The pypowsybl network.
        """
        self._net = net
        self._graph = self._init_graph()
        self._observers = set()

    def __str__(self) -> str:
        """Return a string representation of the network.

        Displays the graph and returns network string.

        Returns:
            str: String representation.
        """
        pos = {n: (self.active_graph.nodes[n]['longitude'], self.active_graph.nodes[n]['latitude'])
               for n in self.active_graph.nodes}
        nx.draw(self.active_graph, with_labels=True)
        plt.show()
        return str(self._net)

    @classmethod
    def load(cls, filepath: Union[str, Path], format: str = 'CGMES') -> "ObfNetwork":
        """
        Load a network from a file.

        Args:
            filepath (Union[str, Path]): Path of the network file.
            format (str, optional): File format. Defaults to 'CGMES'.

        Returns:
            ObfNetwork: Loaded network instance.

        Raises:
            ValueError: If file does not exist.
        """

        filepath = Path(filepath)
        if not filepath.exists():
            raise ValueError(f"File does not exist: {filepath}")

        match format.upper():
            case 'CGMES':
                try:
                    return cls(nw.load(filepath, {'iidm.import.cgmes.post-processors': 'cgmesGLImport'}))
                except Exception as e:
                    logger.error(f"Failed to load CGMES file {filepath}: {e}")
                    raise ValueError(f"Cannot load CGMES file: {e}") from e
            case 'CIGRE':
                return cls._load_cigre(filepath)
            case _:
                logger.warning(
                    f"Unknown format '{format}', creating empty network")
                return cls(nw.create_empty())

    @classmethod
    def _load_cigre(cls, filepath: Path) -> "ObfNetwork":
        """Load CIGRE format from ZIP file.

        Args:
            filepath (Path): Path to the ZIP file.

        Returns:
            ObfNetwork: Loaded network.

        Raises:
            ValueError: If required files are missing or loading fails.
        """

        try:
            with ZipFile(filepath) as z:
                csv_files = [f for f in z.namelist() if f.endswith('.csv')]

                dfs_dict: Dict[str, pd.DataFrame] = {}
                for csv_file in csv_files:
                    basename = csv_file.split('/')[-1]
                    try:
                        with z.open(csv_file) as f:
                            df = pd.read_csv(f, index_col='id')
                            dfs_dict[basename] = df
                            logger.debug(
                                f"Loaded {basename} with {len(df)} rows")
                    except Exception as e:
                        logger.warning(f"Failed to read {csv_file}: {e}")
                        continue

                # Validate required files exist
                missing = [
                    name for name in CIGRE_FILE_NAMES if name not in dfs_dict]
                if missing:
                    raise ValueError(f"Missing required CSV files: {missing}")

                net = nw.create_empty()
                net.create_substations(dfs_dict['Substations.csv'])
                net.create_voltage_levels(dfs_dict['VoltageLevels.csv'])
                net.create_buses(dfs_dict['Buses.csv'])
                net.create_lines(dfs_dict['Lines.csv'])
                net.create_loads(dfs_dict['Loads.csv'])
                net.create_2_windings_transformers(dfs_dict['Trafos.csv'])
                net.create_generators(dfs_dict['Gens.csv'])
                net.create_switches(dfs_dict['Switches.csv'])
                net.create_extensions(
                    'substationPosition', dfs_dict['Coords.csv'])

                lf.run_ac(net)
                return cls(net)

        except Exception as e:
            logger.error(f"Failed to load CIGRE files at {filepath}: {e}")
            raise ValueError(f"Cannot load CIGRE files: {e}") from e

    @property
    def net(self) -> nw.Network:
        """Get the underlying pypowsybl network.

        Returns:
            nw.Network: The network instance.
        """
        return self._net

    @property
    def active_graph(self) -> nx.Graph:
        """Get the active NetworkX graph for the current variant.

        Returns:
            nx.Graph: The active graph.
        """
        return self._graph[self._net.get_working_variant_id()]

    def _init_graph(self) -> Dict[str, nx.Graph]:
        """Create a graph representing the network's topology.

        Nodes are substations, edges are lines.

        Returns:
            Dict[str, nx.Graph]: Dictionary with 'InitialState' graph.
        """

        graph = nx.Graph()

        # Adding substations as vertices
        pos_df = self._net.get_extensions('substationPosition')
        graph.add_nodes_from(pos_df.index)
        nx.set_node_attributes(graph, pos_df.T.to_dict())

        # Adding connected lines as edges
        net_lines = self._net.get_lines().copy()
        connected_lines = net_lines.loc[net_lines['connected1']
                                        & net_lines['connected2']]
        graph.add_edges_from(self._new_edge_list(connected_lines))

        return {'InitialState': graph}

    def _new_edge_list(self, edge_data: pd.DataFrame) -> List[Tuple[str, str, Dict[str, complex]]]:
        """Create a list of edges for the graph from line data.

        Args:
            edge_data (pd.DataFrame): DataFrame with line information.

        Returns:
            List[Tuple[str, str, Dict[str, complex]]]: List of edges.
        """
        edges = []
        net_vl = self._net.get_voltage_levels().copy()
        for idx, row in edge_data.iterrows():
            sub1 = net_vl.loc[row['voltage_level1_id'], 'substation_id']
            sub2 = net_vl.loc[row['voltage_level2_id'], 'substation_id']
            impedance = row['r'] + 1j * row['x']
            edges.append(
                (sub1, sub2, {'id': idx, 'Zabs': np.abs(impedance), 'Yabs': np.abs(1/impedance)}))
        return edges

    def _rmv_edge_set(self, edges_ids: Set[str]) -> Set[Tuple[str, str]]:
        """Get the set of edges to remove based on edge IDs.

        Args:
            edges_ids (Set[str]): Set of edge IDs.

        Returns:
            Set[Tuple[str, str]]: Set of edge tuples.
        """
        edges = set()
        for ni, nj, d in self.active_graph.edges(data=True):
            if d['id'] in edges_ids:
                edges.add((ni, nj))
        return edges

    def register_observer(self, observer: DMU) -> None:
        """Register an observer to be notified of network changes."""
        self._observers.add(observer)

    def notify_reset(self) -> None:
        """Notify all observers to reset their cache."""
        for obs in self._observers:
            obs.reset_cache()

    def net_method(self, name: str) -> Any:
        """Call a method on the underlying pypowsybl network."""
        return getattr(self._net, name)

    def graph_method(self, name: str) -> Any:
        """Call a method on the active graph."""
        return getattr(self.active_graph, name)

    def get_real_bus_id(self, bus_id: str) -> str:
        """Get the real bus ID from a given bus ID."""
        if bus_id == '':
            return ''
        else:
            bus_list = self._net.get_buses()
            try:
                vl_id = str(bus_list.loc[bus_id, 'voltage_level_id'])
                buses_at_voltage = self._net.get_bus_breaker_topology(
                    vl_id).buses
                return buses_at_voltage.index[buses_at_voltage.bus_id == bus_id][0]
            except KeyError as e:
                logger.warning(f"The bus {bus_id} doesn't exist.")
                raise e

    def get_substation_from_bus(self, buses: Union[str, Set[str]]) -> Set[str]:
        """Get unique substations from a set of buses.

        Args:
            buses (Union[str, Set[str]]): Set of buses.

        Returns:
            Set[str]: Set of unique substations.
        """
        bus_df = self._net.get_buses()
        filter_vls = bus_df.loc[list(buses), 'voltage_level_id'].unique()
        vl_df = self._net.get_voltage_levels()
        filter_subs = vl_df.loc[filter_vls, 'substation_id'].unique()
        return set(filter_subs)

        bus_df = self._net.get_buses()
        filter_vls = bus_df.loc[list(buses), 'voltage_level_id'].unique()
        vl_df = self._net.get_voltage_levels()
        filter_subs = vl_df.loc[filter_vls, 'substation_id'].unique()
        return set(filter_subs)

    def select_random_buses(self, nb_buses: int) -> Set[str]:
        """Select a random set of buses."""
        return set(np.random.choice(self._net.get_buses().index, nb_buses, replace=False))

    def select_random_nodes(self, nb_nodes: int) -> Set[str]:
        """Select a random set of nodes from the graph."""
        return set(np.random.choice(list(self.active_graph.nodes), nb_nodes, replace=False))

    def split_isolated(self) -> Tuple[nx.Graph, Set[str]]:
        """Split the network graph into connected subgraph and isolated nodes.

        Returns:
            Tuple[nx.Graph, Set[str]]: Connected subgraph and set of isolated nodes.
        """
        isolated = set(nx.isolates(self.active_graph))
        connected_nodes = [
            n for n in self.active_graph.nodes if n not in isolated]
        return self.active_graph.subgraph(connected_nodes), isolated

    def connectivity_check(self, test_nodes: Set[str]) -> bool:
        """Check if test nodes are in the connected subgraph.

        Args:
            test_nodes (Set[str]): Nodes to check.

        Returns:
            bool: True if connected and no isolated test nodes.
        """
        subgraph, _ = self.split_isolated()
        no_iso_base = test_nodes.issubset(subgraph.nodes)
        connectivity = nx.is_connected(subgraph)
        return (connectivity and no_iso_base)

    def radiality_check(self) -> bool:
        """Return True if the net is radial."""

        subgraph, _ = self.split_isolated()
        return nx.is_tree(subgraph)

    def flip(self, elts: Dict[ElementType, Set[str]]) -> None:
        """Flip the connection state of given elements.

        Args:
            elts (Dict[ElementType, Set[str]]): Elements to flip by type and ID.
        """
        connected = {}
        disconnected = {}

        for etype, eids in elts.items():
            df: pd.DataFrame = getattr(
                self._net, f"get_{etype.value}s")().loc[list(eids)]
            connected_cols = df.columns[df.columns.str.startswith(
                'connected')]
            is_connected = df[connected_cols].all(axis=1)
            conn_ids = is_connected[is_connected].index
            connected[etype] = eids.intersection(conn_ids)
            disconnected[etype] = eids.difference(conn_ids)

        self.modify(disconnected, NetAction.CONNECT)
        self.modify(connected, NetAction.DISCONNECT)

    def modify(self, elts: Dict[ElementType, Set[str]], action: NetAction) -> None:
        """Perform bulk network element modification.

        Args:
            elts (Dict[ElementType, Set[str]]): Elements to modify by type and ID.
            action (NetAction): Action to perform (CONNECT, DISCONNECT, REMOVE).

        Raises:
            ValueError: If invalid action or element not found.
        """
        action_map = {
            NetAction.CONNECT: {
                'net_method': self._net.connect,
                'graph_method': lambda df: self.active_graph.add_edges_from(self._new_edge_list(df))
            },
            NetAction.DISCONNECT: {
                'net_method': self._net.disconnect,
                'graph_method': lambda eids: self.active_graph.remove_edges_from(self._rmv_edge_set(eids))
            },
            NetAction.REMOVE: {
                'net_method': self._net.remove_elements,
                'graph_method': lambda eids: self.active_graph.remove_edges_from(self._rmv_edge_set(eids))
            }
        }

        action_config = action_map[action]

        try:
            for etype, eids in elts.items():
                # Skip empty sets
                if not eids:
                    continue

                # Special handling for lines (graph updates)
                if etype == ElementType.LINE:
                    lines_df = self._net.get_lines().loc[list(eids)]
                    action_config['graph_method'](
                        lines_df if action == NetAction.CONNECT else eids)

                # Bulk network operation
                for eid in eids:
                    try:
                        action_config['net_method'](eid)
                        self.notify_reset()
                    except Exception as e:
                        logger.warning(
                            f"Failed to {action.value} {etype.value}: {eid} - {e}")

        except Exception as e:
            logger.error(f"Failed bulk {action.value}: {e}")
            raise ValueError(f"Failed to {action.value} elements: {e}") from e

    def create_compartments(self, subs_df: pd.DataFrame, pos_df: pd.DataFrame, vl_df: pd.DataFrame, bus_df: pd.DataFrame) -> None:
        """
            Create full compartments in the network: substations with buses and voltage levels.
        """

        # Add substations to the net
        self._net.create_substations(subs_df)
        self._net.create_extensions('substationPosition', pos_df)
        self._net.create_voltage_levels(vl_df)
        self._net.create_buses(bus_df)

        # Update the graph
        self.active_graph.add_nodes_from(pos_df.index)
        nx.set_node_attributes(self.active_graph, pos_df.T.to_dict())

    def create_lines(self, lines_df: pd.DataFrame) -> None:
        """Create lines in the network."""
        self._net.create_lines(lines_df)

    def create_loads(self, loads_df: pd.DataFrame) -> None:
        """Create loads in the network."""
        self._net.create_loads(loads_df)

    def clone_variant(self, src: str, target: str, overwrite: bool = True, activate: bool = True) -> None:
        """Clone a network variant and its graph.

        Args:
            src (str): Source variant.
            target (str): Target variant name.
            overwrite (bool, optional): Overwrite if exists. Defaults to True.
            activate (bool, optional): Activate the clone. Defaults to True.
        """
        try:
            self._net.clone_variant(src, target, overwrite)
            self._graph[target] = self.active_graph.copy()
        except Exception:
            logger.warning(f"The variant {target} already exists.")
            pass
        finally:
            if activate:
                self._net.set_working_variant(target)

    def remove_variant(self, variant: str, target: str = 'InitialState') -> None:
        """Remove a variant and switch to the target variant."""
        self._net.set_working_variant(target)
        self._net.remove_variant(variant)
        self._graph.pop(variant)

    def save(self, folderpath: Union[str, Path], format: str = 'CGMES') -> None:
        """Save the network and graph to a folder."""
        folder = Path(folderpath)
        folder.mkdir(parents=True, exist_ok=True)
        self._net.save(folder, format)
        nx.write_gexf(self.active_graph, f"{folder}/graph.xml")


if __name__ == '__main__':
    logger.setLevel(0)
    network = ObfNetwork.load('data/CIGRE_LV_Last.zip', 'CIGRE')
    network.save('data/test_save')
    print(network)
    # graph = nx.read_gexf('data/test_save/graph.xml')
    # pos = {n: (graph.nodes[n]['longitude'], graph.nodes[n]['latitude'])
    #        for n in graph.nodes}
    # nx.draw(graph, pos, with_labels=True)
    # plt.show()
