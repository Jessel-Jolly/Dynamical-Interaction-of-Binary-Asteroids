import numpy as np
from matplotlib import pyplot as plt

from parallel import *


if __name__ == "__main__":
    distances = np.linspace(5,10,11)
    eccentricities = np.linspace(0,0.9,19)
    inclinations = np.linspace(68,88,21)
    updates = np.array([{"inner orbit.an_km":d, "inner orbit.en":e, "inner orbit.inclination_deg":i} for i in inclinations for e in eccentricities for d in distances])
    
    #M = parallel_continue('121_runs')
    check_progress("121_runs")

'''
M, updates= load_multi_objects("121_runs", load_updates=True)
for i, m in enumerate(M):
    print(updates[i])
    m.plot3(track=0,trail=3e7,nsphere=12)
    plt.show()"""
'''