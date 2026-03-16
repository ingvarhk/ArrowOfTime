import numpy as np
import numpy.random as r
import matplotlib.pyplot as plt

import networkx as nx
from networkx.drawing.nx_pydot import graphviz_layout

from ts2vg import HorizontalVG

from scipy.stats import entropy as KLD
from scipy.io import loadmat


# Definerer dictionary med datafilerne
data_struct = {
    "Sep. 3rd, 2013": "PeterP-2013-09-03_dataset1.spikes.cellinfo.mat",
    "Sep. 4th, 2013": "PeterP-2013-09-04_dataset1.spikes.cellinfo.mat",
    "Oct. 10th, 2013": "PeterP-2013-10-10_dataset1.spikes.cellinfo.mat",
    "Feb. 27th, 2014": "PeterP-2014-02-27_dataset1.spikes.cellinfo.mat",
    "Mar. 27th, 2014": "PeterP-2014-03-27_dataset1.spikes.cellinfo.mat"
}

# Klasse der bruges til at uddrage den faktiske forsøgsdata
class DataParser:
    def __init__(self, file: str = "Sep. 3rd, 2013"):
        # Loader data fra matlib data-format
        out = loadmat("data/" + data_struct[file])
        spikes = out["spikes"][0][0]

        self.data = {}
        # Opdeler ift. om der er antal frames eller tid på aksen
        self.data["Frames"] = [neuron.transpose()[0] for neuron in spikes[1][0]]
        self.data["Seconds"] = [neuron.transpose()[0] for neuron in spikes[2][0]]


    # Returnerer bare den rå data
    def get_raw_data(self, unit: str = "Seconds"):
        return self.data[unit]
    

    # Flytter "vindue" med bredde delta_t og tæller antallet af neuron-affyringer inden for
    def get_time_series(self, delta_t: float = 5, unit: str = "Seconds"):
        # Alle neuroner i en lang array
        data = np.concatenate(self.data[unit])

        # Definerer de vinduer vi vil kigge på
        bins = np.arange(np.min(data), np.max(data)+delta_t, delta_t)

        # Opdeler i bins ud fra de vinduer/bins vi definerede
        sliced_data, edges = np.histogram(data, bins)
        return np.array([edges[1:], sliced_data])



# Klasse der kan bruges til at generere kunstige tidserier/data
class DataGenerator:
    def __init__(self, N: int = 200):
        self.N = N
        self.t = np.arange(self.N)


    # Random data (ukorreleret)
    def uniform_distribution(self):
        x = r.uniform(0, 1, self.N)
        return np.array([self.t, x])


    # Fraktal data
    def brownian_motion(self, T: float = 10.0):
        dt = T / self.N
        dW = np.random.normal(0, np.sqrt(dt), self.N)
        W = np.cumsum(dW)
        return np.array([self.t, W])


    # Korreleret data (Ornstein-Uhlenbeck)
    def ou_fourier(self, tau: float = 10.0):
        # Funktion der genererer et 'short range' korreleret datasæt med N punkter. Tau afgør hvor hurtigt degree-distribution aftager.
        # u_hat og x_hat er variable i 'Fourier-rummet'.

        u = np.random.randn(self.N)     #1) Gauss(0,1,N)
        u_hat = np.fft.fft(u)           #2) FFT

        C = np.exp(-self.t / tau)       # Korelationsfunktion

        S = np.real(np.fft.fft(C))
        S0 = S - S.min()                #3) Minimal subtraction procedure med C-funktion (short range korelationsfunktion)

        x_hat = u_hat * np.sqrt(S0)     #4) Filter (sørger for, at der ikke kommer ikke-fysiske værdier)
        x = np.real(np.fft.ifft(x_hat)) #5) IFFT

        return np.array([self.t, (x - x.mean()) / x.std()]) # Normaliserer data til at have middelværdi 0 og standardafvigelse 1


    # Konservativt kaos (Arnolds Cat Map)
    def arnolds(self):
        x = r.uniform(0, 1)
        y = r.uniform(0, 1)
        X = [x]
        for i in range(self.N-1):
            x = (x + y) % 1
            y = (x + 2*y) % 1
            X.append(x)
        return np.array([self.t, X])


    # Dissipativ data (Logistic Map)
    def logistic_map(self, r: float = 4.0):
        x = np.random.uniform(0, 1)
        X = [x]
        for i in range(self.N-1):
            x = r * x * (1 - x)
            X.append(x)
        return np.array([self.t, X])



# Klasse der indeholder en visibility graph bygget på en tidsserie
class VisibilityGraph:
    def __init__(self, time_series: np.ndarray, directional: bool = True):
        self.time_series = time_series
        self.directional = directional

        self.hvg = HorizontalVG(directed = "left_to_right" if directional else None)
        self.hvg.build(self.time_series[1].tolist(), self.time_series[0].tolist())

        self.G = self.hvg.as_networkx()


    # Degree distribution, P(k)
    def degree_dist(self, direction : str, showPlot: bool = False, lnAxis: bool = False):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree.")
        if direction not in ["in", "out"]: raise Exception("You must specify direction 'in' or 'out'.")

        # Udregner enten in-degree eller out-degree for hver node, afhængigt af den angivne retning
        degrees = np.array(self.G.out_degree() if direction == "out" else self.G.in_degree())[0:,1]
        #print("Degrees:", degrees)

        if showPlot:
            bins = np.arange(min(degrees) - 0.5, max(degrees) + 1.5, 1)
            plt.hist(degrees-0.5, bins, edgecolor='black', linewidth=1.2, rwidth=0.7) # Histogram som viser fordelingen af disse
            plt.title(direction.capitalize() + " degree distribution")
            plt.xticks(range(min(degrees), max(degrees) + 1))

            if lnAxis: plt.yscale('log'); plt.xscale('log')
            plt.show()
        
        degree_dist, _ = np.histogram(degrees, bins=max(degrees)+1)
        return degree_dist


    # Degree degree distrubution, P(k, k')
    def degree_degree_dist(self, direction: str, sum_degrees: bool = False):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree.")
        if direction not in ["in", "out"]: raise Exception("You must specify direction 'in' or 'out'.")

        degrees = self.G.out_degree() if direction == "out" else self.G.in_degree()
        edges = self.G.edges() if direction == "out" else self.G.in_edges()

        k_list = []
        kk_list = []

        # Kigger på alle forbindelser mellem to noder
        for u, v in edges:
            k_val = degrees[u] if direction == "out" else degrees[v] # Nodens egen degree
            kk_val = degrees[v] if direction == "out" else degrees[u] # Naboens degree
            
            k_list.append(k_val)
            kk_list.append(kk_val)

        # Find max grad for at definere grid-størrelsen
        max_k = int(max(max(k_list), max(kk_list)))
        bins = np.arange(max_k+1)

        # Matrice med antallet af forbindelser mellem noder med grad k (vandret) og noder med grad k' (lodret)
        degree_degree_dist, _, _ = np.histogram2d(k_list, kk_list, bins=bins)
        return degree_degree_dist.transpose()


    # Tegn tidsserien
    def plot_time_series(self):
        plt.vlines(self.time_series[0], ymin=0, ymax=self.time_series[1], colors='r', linestyles="solid")
        plt.show()
    

    # Tegner vandrette linjer mellem hver søjle i tidsserien (HVG visualisering)
    def plot_horizontal_visibility(self):
        plt.figure()
        plt.vlines(self.time_series[0], ymin=0, ymax=self.time_series[1], colors='r', linestyles="solid")
        for edge in self.G.edges():
            t1, t2 = edge
            y1, y2 = self.time_series[1][t1], self.time_series[1][t2]

            y = max(y1, y2) if y1 < 0 and y2 < 0 else min(y1, y2) # Find det laveste punkt mellem de to noder
            plt.plot([t1, t2], [y, y], 'b-')
        plt.show()


    # Tegn nætværket
    def plot_network(self, springy: bool = False):
        if springy: # Spring layout visualisering
            pos = graphviz_layout(self.G, prog="sfdp") # Bruger graphwiz til at lave layout for visualisering af netværket
            nx.draw(self.G, pos, node_size = 10) # Tegner denne visualisering
        else: # Flad visualisering
            pos = {i: (x, 0) for i, x in enumerate(self.time_series[0])} # Dictionary som fortæller koordinaterne til hver node, lægger dem på en vandret linje
            nx.draw(self.G, pos = pos, connectionstyle="arc3, rad=-0.7", node_size = 10) # Tegn grafen G
        plt.show()
    

    # Udregner den gennemsnitlige længde af den korteste vej mellem alle nodes
    def get_avg_path_length(self):
        G_undirected = self.G.to_undirected()
        return nx.average_shortest_path_length(G_undirected)
    

    # Udregner den gennemsnitlige clustering koefficient
    def get_avg_clustering_coeff(self):
        G_undirected = self.G.to_undirected()
        return nx.average_clustering(G_undirected)
    
    # Udregner Kullback-Leibler divergence mellem in-degree og out-degree fordelingerne
    def get_kld(self, degree_degree: bool = False):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree to compare.")

        if degree_degree:
            hyp_out = self.degree_degree_dist("out").flatten()
            hyp_in = self.degree_degree_dist("in").flatten()
        else:
            # Find degree distribution for både in og out
            hyp_out = self.degree_dist("out")
            hyp_in = self.degree_dist("in")

        # Pad to same length
        max_len = max(len(hyp_out), len(hyp_in))
        P = np.zeros(max_len)
        P[:len(hyp_out)] = hyp_out
        Q = np.zeros(max_len)
        Q[:len(hyp_in)] = hyp_in

        # Undgå nul-værdier, da KLD (og log) ikke er defineret for 0.
        P = P + 1e-10
        Q = Q + 1e-10

        # Normalsér, da KLD kun virker for sandsynlighedsfordelinger (med areal 1)
        P = P / np.sum(P)
        Q = Q / np.sum(Q)

        return KLD(P, Q)