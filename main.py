import numpy as np
from matplotlib import pyplot as plt

from parallel import load_multi_objects, parallel, parallel_continue


if __name__ == "__main__":
    distances = np.linspace(5,10,11)
    eccentricities = np.linspace(0,0.9,19)
    inclinations = np.linspace(68,88,21)
    updates = np.array([{"inner orbit.an_km":d, "inner orbit.en":e, "inner orbit.inclination_deg":i} for i in inclinations for e in eccentricities for d in distances])
    
    #M = parallel("Itokawa.toml", updates, 3e9, obj=False, nsave=100, savefile=True, folder="121_runs", timer=True,verbose=True,overwrite=True)
    M = parallel_continue('121_runs')
'''
M, updates= load_multi_objects("121_runs", load_updates=True)
for i, m in enumerate(M):
    print(updates[i])
    m.plot3(track=0,trail=3e7,nsphere=12)
    plt.show()"""
'''