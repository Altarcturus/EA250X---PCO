import pypowsybl as ps

n = ps.network.create_ieee14()
results = ps.loadflow.run_ac(n)
print(results)