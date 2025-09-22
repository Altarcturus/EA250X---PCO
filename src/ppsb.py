import pypowsybl

# Load or create a PowSyBl network model
network = pypowsybl.network.create_ieee14() # type: ignore

# Define export parameters as a dictionary
export_params = {
    "iidm.export.cgmes.profiles": ["EQ", "SSH", "SV", "TP"],  # Profiles to export
    "iidm.export.cgmes.modeling-authority-set": "powsybl.org",
    "iidm.export.cgmes.sourcing-actor": "some-actor",
    "iidm.export.cgmes.update-dependencies": True,
    # Add other export options as needed
}

# Specify export path and file base name
export_path = "data/test/network_export"
base_name = "network_export"

# Call export function (hypothetical API)
#pypowsybl.export.cgmes(network, export_path, base_name, export_params)
network.save(export_path, format='CGMES', parameters=export_params)
print(f"Network exported to CIM-CGMES format in {export_path}")
