import numpy as np

from Mass import *
from run import *

updates = []
e1, e2= np.loadtxt("ellipsoids.csv", delimiter=",", skiprows=1)
rho1 = 1930
rho2 = 2450
m1 = mass_ellipsoid(*e1[:3], rho1)
m2 = mass_ellipsoid(*e2[:3], rho2)
ah = hill_semimajor(m1,m2,1.9885e30,0.1,0.2801776,1.32405*1.496e+11)/1000

for a in np.append(np.arange(5,ah,2),ah):
    updates.append({"inner orbit.an_km": a})
updates = np.array(updates)
m = parameter_sweep("Itokawa.toml", updates)
run(m,3e9,verbose=True,updates=updates)
for i, config in enumerate(m):
        config.plot3(track=0, trail=3e6, nsphere=12)
        print(f"Showing: {updates[i]}")
        plt.show()
