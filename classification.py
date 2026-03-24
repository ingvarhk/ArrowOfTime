import numpy as np
from library import DataGenerator, VisibilityGraph

generator = DataGenerator(1_000_000)
ts_konservativ = generator.arnolds()
ts_dissipativ = generator.logistic_map()

hvg_konservativ = VisibilityGraph(ts_konservativ)
hvg_dissipativ = VisibilityGraph(ts_dissipativ)

print(hvg_konservativ.get_kld())
print(hvg_dissipativ.get_kld())

# DD results

#0.0003830773310075052
#2.955585855361856

# D
#2.207771504019815e-06
#0.38659604108105844