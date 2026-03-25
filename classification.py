import numpy as np
from library import DataGenerator, VisibilityGraph

generator = DataGenerator(1_000_000)

kld_konservativ = []
kld_dissipativ = []

kld_dd_konservativ = []
kld_dd_dissipativ = []

for i in range(0, 100):
    ts = generator.arnolds()
    hvg = VisibilityGraph(ts)
    kld_konservativ.append(hvg.get_kld())
    kld_dd_konservativ.append(hvg.get_kld(True))

    del ts
    del hvg

    ts = generator.logistic_map()
    hvg = VisibilityGraph(ts)
    kld_dissipativ.append(hvg.get_kld())
    kld_dd_dissipativ.append(hvg.get_kld(True))

    del ts
    del hvg

    print(i)

print("")
print("MEAN: KLD (arnold):", np.mean(kld_konservativ))
print("MEAN: KLD (logistic):", np.mean(kld_dissipativ))
print("")
print("MEAN: KLD (arnold), degree-degree:", np.mean(kld_dd_konservativ))
print("MEAN: KLD (logistic), degree-degree:", np.mean(kld_dd_dissipativ))