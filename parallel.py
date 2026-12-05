from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from multistar import multi

from run import parameter_sweep


def run_multistar(args):
    """ Runs single multistar object and can save to a file or return empty for memory saving.

    Args:
        args (list): List containing index, multistar object and other optional arguments to run.

    Returns:
        i (int): Index in array
        m (multistar): Multistar object
    """
    i, m, time, nsave, obj, savefile, folder = args
    if nsave is None:
        m.rund(time)
    else:
        m.rund(time,nsave=nsave)
    if savefile:
        name = ("" if folder is None else folder+"/") + str(i) + ".xz"
        m.save(name)
    if obj:
        return i, m
    return i, None

def run_parallel(M,time,nsave=1,obj=True,savefile=False,folder=None):
    """Runs simulation in parallel for multistar objects in array

    Args:
        M (ndarray): Array of multistar objects.
        time (float): Time to run simulation
        nsave (int, optional): Number of points saved. Defaults to 1.
        obj (bool, optional): If object should be saved in memory or not. Defaults to True.
        savefile (bool, optional): If objects should be saved as output files or not. Defaults to False.
        folder (str, optional): Folder to save objects as files to. Defaults to None.
    
    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    def task_generator():
        for i, m in enumerate(M):
            yield (i, m, time, nsave, obj, savefile, folder)

    with Pool() as pool:
        results = pool.imap_unordered(run_multistar, task_generator())
        for i, result in results:
            M[i] = result
    return M

def parallel(file, updates, time, nsave=1, obj=True, savefile=False, folder=None):
    """Creates and runs parallel simulations for array of multistar objects differing by updates.

    Args:
        file (str): .toml file name
        updates (ndarray): Array of dictionaries to update .toml file
        time (float): Time to run simulation
        nsave (int, optional): Number of points saved. Defaults to 1.
        obj (bool, optional): If object should be saved in memory or not. Defaults to True.
        savefile (bool, optional): If objects should be saved as output files or not. Defaults to False.
        folder (str, optional): Folder to save objects as files to. Defaults to None.

    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    if savefile:
                if folder is not None:
                    Path(folder).mkdir(parents=True,exist_ok=True)
                rows = []
                for i, variables in enumerate(updates):
                    row = {"index": i}
                    row.update(variables)
                    rows.append(row)
                df = pd.DataFrame(rows)
                name = ("" if folder is None else folder+"/") + "updates.csv"
                df.to_csv(name, index=False)
    M = parameter_sweep(file,updates)
    M = run_parallel(M,time,nsave=nsave,obj=obj,savefile=savefile,folder=folder)
    return M

def load_multi_objects(folder,load_updates=True):
    """Loads multistar objects and the csv with updates.

    Args:
        folder (str): Folder containing files
        load_updates (bool, optional): If updates is loaded in as well.

    Returns:
        M (ndarray): Array of multistar objects after simulation.
        updates (ndarray): Array of dictionaries that were used to update .toml file.
    """
    if load_updates:
        df = pd.read_csv(("" if folder is None else folder+"/") + "updates.csv")
        updates = []
    if folder is None:
        folder = "."
    M = []
    for i in range(len(df) if load_updates else len(list(Path(folder).glob("*.xz")))):
        if load_updates:
            updates.append(df.iloc[i].drop("index").to_dict())
        filename = ("" if folder is None else folder+"/") + f"{i}.xz"
        m = multi(filename)
        M.append(m)
    if load_updates:
        return M, updates
    return M

if __name__ == "__main__":
    updates = [{"inner orbit.an_km": 5},{"inner orbit.an_km": 6}]
    M = parallel("Itokawa.toml", updates, 3e10, obj=True,nsave=2,savefile=True,folder="test_parallel")
    M_read, updates_read = load_multi_objects("test_parallel")
    for i in range(len(updates)):
        print(updates[i])
        M[i].plot3(track=0,trail=3e7,nsphere=12)
        plt.show()
        print(updates_read[i])
        M_read[i].plot3(track=0,trail=3e7,nsphere=12)
        plt.show()
        

