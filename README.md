# Master-Thesis
This repository contains the code developed during my Master Thesis at KTH.s

# Organisation
The runfile is 'src/main/main.py'.
In the 'data' folder:
 - $\texttt{figure}$ contains all figures used for presentations and reports throughout the project
 - $\texttt{net}$ contains the network data (CIGRE network)
 - $\texttt{params}$ contains the parameter files to perform the simulations
 - $\texttt{simulations}$ stores all the simulations 

# Objects
Here is a list of the major objects used in the algorithms along with their purpose:
 - $\texttt{ObfNetwork}$ represents the network and its obfuscated versions throughout the obfuscation process. Each network is maintained as both a PyPowSyBl network (tracking electrical values) and a NetworkX graph (representing topology). This object serves as the central data structure modified and analysed by all other algorithm components.
 - $\texttt{ScenarioState}$ encapsulates a single obfuscation pattern, specifying the selected fake and noisy elements. This object contains all necessary information to apply a specific obfuscation pattern to the target network.
 - $\texttt{Obfuscator}$ manages the core obfuscation process, including dummy element generation at search initialization and the creation/application of obfuscation patterns to the network.
 - Distance Measuring Units are objects that take care of calculating the various distances that were presented in this report, especially the divergences $d_{res}^{(c)}$, $d_{res}^{(p)}$ and $d_{res}^{(n)}$. They all follow the same framework, having stored the values for the initial network, and recalculating the Minkowski distance with the current values when needed. 
- $\texttt{BeamSearch}$ handles the search process at the higher level, giving instructions to the entities and managing the various steps of the search.

# Usage
The main use case is to run multiple simulations via the loop in main.py, obfuscating the network several times and optionally changing the parameters for each run. A second use case is to load and display the results from a given simulation folder, providing visualizations of various evolutions and indicators for that specific simulation. Comment out whichever section is not needed.