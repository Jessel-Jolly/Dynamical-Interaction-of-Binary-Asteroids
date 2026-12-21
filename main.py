import numpy as np
from matplotlib import pyplot as plt

from parallel import *
from multistar import multi
from impact import *


if __name__ == "__main__":
    distances = np.linspace(5,25,6)
    eccentricities = np.linspace(0,0.8,5)
    inclinations = np.linspace(75,90,4)
    ascending = np.linspace(0,90,19)
    periapsis = np.linspace(0,90,19)
    updates = np.array([{"inner orbit.an_km":d, "inner orbit.en":e, "inner orbit.inclination_deg":i, "inner orbit.ascending_deg": a,"inner orbit.periapsis_deg": p} for e in eccentricities for i in inclinations for d in distances for a in ascending for p in periapsis])
    M = parallel("Itokawa.toml", updates, 3e10, obj=False,nsave=2,savefile=True,folder="asc-peri",timer=True,verbose=True,compact=True)
    #check_progress("121_runs")
    
"""
M, updates= load_multi_objects("121_runs", load_updates=True)
for i, m in enumerate(M):
    if m.status == 1:
        print(i, updates[i])
        m.plot3(track=0,trail=3e7,nsphere=12)
        plt.show()"""
'''
M, updates= load_multi_objects("121_runs", load_updates=True)
print(updates[35])
a = M[35]
a.plot3(track=0,trail=3e7,nsphere=12)
plt.xlim(-1.5,1.5)
plt.ylim(-2,2)
plt.gca().set_zlim(-0.5,1.5)
plt.gca().view_init(elev=-20, azim=145, roll=180)
plt.savefig("goodcol.pdf",dpi=300, bbox_inches="tight",pad_inches=0)
plt.show()'''

#3d
'''
M, updates, keys= load_multi_objects("121_runs", load_updates=True, array=True)
colours = np.array(["g" if if_collide(m) == 1 else "r" for m in M])

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(updates[:, 0], updates[:, 1], updates[:, 2], c=colours, s=5)

ax.set_xlabel(keys[0])
ax.set_ylabel(keys[1])
ax.set_zlabel(keys[2])

plt.show()
'''
'''
#2d
M, updates, keys= load_multi_objects("121_runs", load_updates=True, array=True)
'''
M, updates, keys= load_multi_objects("121_runs", load_updates=True, array=True)
status = np.array([if_collide(m) for m in M])
status.0 = 0.

fig = plt.figure()