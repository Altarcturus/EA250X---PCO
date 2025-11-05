# Master-Thesis
This repo contains the code developed during my master thesis at KTH.


# Meeting
Upgrades from last time:
 - Now I have a full pipeline, going from a initial net to a final obfuscated net in CIM
 - No more loops, using a graph approach with beam search (to explain) - (I still have the loop system)
 - Using a simple score (to explain) -> maximizing noise and topo obf, minimizing distance
 - Using random selection for the initial start point and the neighbours determination
 - Computationally lighter but risk of missing an optimum of course, though the loops did not ensure that either.
 - 


Questions:
 - Use of DP and Exponential Mechanism ? Things have changed a lot since the beginning of the project
 - Still usable, but it's not the case now that's my point
 - DP : pb of the scale of the noise depending on the value that is targeted
 - Exponential mechanism : for moving elements from one point to another, but not deleting / creating so no gurantee of that working either !


 Needs to be done:
 - Think about what the scenario state should contain to help the neighbour selection best
 - Smart starting point, with a realistic obfuscated net
 - Smart neighbour creation, realistic also (look at graph connection) -> 
 - Tune the score
 - Group elements together: connect / disconnect groups of elements, apply various noise on various areas
 - Time optimization to gain computation time (ex: checking cap only on a part of the busses to gain time, cut the iteration loop if the distance gets too far, ...)

 Remarks:
 - 
