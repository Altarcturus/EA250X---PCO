import pypowsybl as pp

network = pp.network.load('data/example_cim/CGMES_v2.4.15_SmallGridTestConfiguration_BaseCase_Complete_v3.0.0.zip',
                          {'iidm.import.cgmes.post-processors': 'cgmesGLImport'})

network.clone_variant('InitialState', 'Variant')
network.set_working_variant('Variant')
network.update_generators(
    id='044ca8f0-c766-11e1-8775-005056c00008', target_p=50.0)
print(network.get_generators())
network.set_working_variant('InitialState')
print(network.get_generators())
