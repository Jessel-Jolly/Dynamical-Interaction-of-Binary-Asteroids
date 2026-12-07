import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
from multistar import multi as M


def parameter_sweep(file, updates,silent=False):
    """Sweeps multistar over given parameters.

    Args:
        file (string): Location of toml file
        updates (ndarray): Array of dictionaries of paramter changes.
        silint (bool): If code will announce changes. Defaults is False

    Returns:
        m (ndarray): Array of multistar objects.
    """
    m = []
    for u in updates:
        if silent:
            with contextlib.redirect_stdout(io.StringIO()):
                m.append(M(file, update=u, silent=True))
        else:
            m.append(M(file, update=u, silent=True))
    return np.array(m)

def run(m, time, verbose=False, updates=None):
    """Runs multistar objects over set time.

    Args:
        m (ndarray): Array of multistar objects.
        time (float): Time to run the simulation.
        verbose (bool): If code will announce what is running. Default is True.
        updates (ndarray): Array of dictionaries of paramter changes. Default is None.
    """
    for i,config in enumerate(m):
        if verbose:
            print(f"Running: {updates[i]}")
        config.rund(time)

if __name__ == "__main__":
    updates = [{"inner orbit.an_km": 5},{"inner orbit.an_km": 6}]
    m = parameter_sweep("Itokawa.toml", updates)
    run(m,3e10)
    for i, config in enumerate(m):
        config.plot3(track=0, trail=3e6, nsphere=12)
        plt.title(str(updates[i]))
        plt.show()
