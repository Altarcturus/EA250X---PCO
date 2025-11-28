from SimUtils import load_network, create_fake_line
from Obfuscator import Obfuscator

import time

net = load_network(
    'data/CIGRE_LV_2.zip', 'CIGRE')
print(net.get_extensions('substationPosition'))
obf = Obfuscator(net)
start = time.time()
obf._create_fake_lines(nb_lines=15, sensitivity=0.5)
print(f"Done in {time.time()-start} s.")
print(net.get_lines())
