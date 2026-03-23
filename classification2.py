import numpy as np
from library import DataGenerator, VisibilityGraph

sum1 = []
sum2 = []
for i in range(0, 10, 1):
    generator = DataGenerator(1_000_000)
    ts_konservativ = generator.uniform_distribution()
    ts_dissipativ = generator.ou_fourier()

    hvg_konservativ = VisibilityGraph(ts_konservativ)
    hvg_dissipativ = VisibilityGraph(ts_dissipativ)

    sum1.append(hvg_konservativ.get_kld())
    sum2.append(hvg_dissipativ.get_kld())
    print(i)

print(np.mean(sum1))
print(np.mean(sum2))

# DD results
#0.0005461390963901367
#0.0010667824351117867

#5.4718000111387516e-05
#3.1453762396792736e-05