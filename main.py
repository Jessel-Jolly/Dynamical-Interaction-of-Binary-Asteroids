import numpy as np
from matplotlib import pyplot as plt

from parallel import *
from multistar import multi
from impact import *


if __name__ == "__main__":
    '''
    distances = np.linspace(5,10,11)
    eccentricities = np.linspace(0,0.9,19)
    inclinations = np.linspace(68,88,21)
    updates = np.array([{"inner orbit.an_km":d, "inner orbit.en":e, "inner orbit.inclination_deg":i} for i in inclinations for e in eccentricities for d in distances])
    '''
    distances = np.linspace(5,20,16)
    eccentricities = np.linspace(0,0.9,10)
    updates = np.array([{"inner orbit.an_km":d, "inner orbit.en":e} for e in eccentricities for d in distances])
    M = parallel("Itokawa.toml", updates, 3e10, obj=True,nsave=2,savefile=True,folder="an-e",timer=True,verbose=True)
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

