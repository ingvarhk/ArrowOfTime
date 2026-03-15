import numpy as np
import numpy.random as r
import matplotlib.pyplot as plt

import networkx as nx
from networkx.drawing.nx_pydot import graphviz_layout

from ts2vg import HorizontalVG
from scipy.stats import entropy as KLD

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
    def __init__(self, time_series : np.ndarray, directional = True):
        self.time_series = time_series
        self.directional = directional

        self.hvg = HorizontalVG(directed = "left_to_right" if directional else None)
        self.hvg.build(self.time_series[1].tolist(), self.time_series[0].tolist())

        self.G = self.hvg.as_networkx()
        
        # Compute out-degrees and in-degrees (todo: look into using ts2vg to perform this??)
        self.out_degrees = [self.G.out_degree(n) for n in self.G.nodes()]
        self.in_degrees = [self.G.in_degree(n) for n in self.G.nodes()]

    # Degree distribution
    def degree_dist(self, direction : str, showPlot = False, lnAxis = False):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree.")
        if direction not in ["in", "out"]: raise Exception("You must specify direction 'in' or 'out'.")

        if direction == "in": degrees = self.in_degrees # Liste over hver nodes in-degree
        elif direction == "out": degrees = self.out_degrees # Liste over hver nodes out-degree
        else: raise Exception("You must specify direction 'in' or 'out'.")

        if showPlot:
            plt.hist(degrees, max(degrees)) # Histogram som viser fordelingen af disse
            plt.title(direction.capitalize() + " degree distribution")

            if lnAxis: plt.yscale('log'); plt.xscale('log')
            plt.show()
        
        return degrees

    def degree_degree_dist(self, direction: str, bins: int = None, normalize: bool = False, showPlot: bool = False, plot3d: bool = False):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree.")
        if direction not in ["in", "out"]: raise Exception("You must specify direction 'in' or 'out'.")

        if direction == "out":
            degrees = self.G.out_degree
            neighbours = self.G.successors # TODo: Make sure that this is the correct way of looking at the neighbors???
        else:
            degrees = self.G.in_degree
            neighbours = self.G.predecessors

        par = []
        for n in self.G.nodes():
            k = degrees(n)
            for nbr in neighbours(n):
                k2 = degrees(nbr)
                par.append([k, k2])

        degree_degrees = np.array(par)
        print(degree_degrees)

        k = degree_degrees[:, 0] # Liste over hver nodes in/out-degree
        kk = degree_degrees[:, 1] # Liste over hver nodes in/out-degree for deres naboer
        
        max_k = int(max(k.max(), kk.max()))
        tabel, _, _ = np.histogram2d(k, kk, bins=max_k + 1, range=[[0, max_k + 1], [0, max_k + 1]])

        return tabel

    # Tegn tidsserien
    def plot_time_series(self):
        plt.vlines(self.time_series[0], ymin=0, ymax=self.time_series[1], colors='r', linestyles="solid")
        plt.show()
    
    # Tegner vandrette linjer mellem hver søjle i tidsserien
    def plot_horizontal_visibility(self):
        plt.vlines(self.time_series[0], ymin=0, ymax=self.time_series[1], colors='r', linestyles="solid")
        for edge in self.G.edges():
            t1, t2 = edge
            y1, y2 = self.time_series[1][t1], self.time_series[1][t2]

            y = max(y1, y2) if y1 < 0 and y2 < 0 else min(y1, y2) # Find det laveste punkt mellem de to noder
            plt.plot([t1, t2], [y, y], 'b-')
        plt.show()

    # Tegn nætværket
    def plot_network(self, springy = False):
        if springy: # Spring layout visualisering
            pos = graphviz_layout(self.G, prog="sfdp") # Bruger graphwiz til at lave layout for visualisering af netværket
            nx.draw(self.G, pos, node_size=10) # Tegner denne visualisering
        else: # Flad visualisering
            pos = {i: [i, 0] for i in self.time_series[0]} # Dictionary som fortæller koordinaterne til hver node, lægger dem på en vandret linje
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
    def get_kld(self):
        if not self.directional: raise Exception("This graph is undirected, so there is no 'in' or 'out' degree to compare.")

        # Løs problem med, at in/out har forskellig antal bins og derfor ikke kan sammenlignes
        max_degree = max(max(self.out_degrees), max(self.in_degrees))

        # Lav histogram med samme antal bins for både in-degrees og out-degrees
        hyp_out, _ = np.histogram(self.out_degrees, bins=max_degree, range=(0, max_degree))
        hyp_in, _ = np.histogram(self.in_degrees, bins=max_degree, range=(0, max_degree))

        # Undgå nul-værdier, da KLD (og log) ikke er defineret for 0.
        hyp_out = hyp_out + 1e-10
        hyp_in = hyp_in + 1e-10

        # Normalsér, da KLD kun virker for sandsynlighedsfordelinger (med areal 1)
        hyp_out = hyp_out / np.sum(hyp_out)
        hyp_in = hyp_in / np.sum(hyp_in)

        KLD_0 = KLD(hyp_out, hyp_in)
        return KLD_0


dg = DataGenerator(N=100)
ts = dg.ou_fourier(tau=10.0)

vg = VisibilityGraph(ts)
vg.plot_time_series()
# Joint distribution P(k, k') over directed edges (out-degree pairs)
_, H_out  = vg.degree_degree_dist("out", showPlot=True)
_, H_in  = vg.degree_degree_dist("in", showPlot=True)

print("hist", H_out)
print("hist", H_in)