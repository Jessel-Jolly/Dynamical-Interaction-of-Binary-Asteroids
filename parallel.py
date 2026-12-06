import json
import time as T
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
    i, m, time, nsave, obj, savefile, folder, parameterfunc = args
    start = T.time()
    if nsave is None:
        m.rund(time)
    else:
        m.rund(time,nsave=nsave)
    if parameterfunc is not None:
        parameterfunc(i, m, folder)
    if savefile:
        name = ("" if folder is None else folder+"/") + str(i) + ".xz"
        m.save(name)
    runtime = T.time() - start
    if obj:
        return i, m, runtime
    return i, None, runtime

def run_parallel(M,time,nsave=1,obj=True,savefile=False,folder=None,parameterfunc=None,verbose=False):
    """Runs simulation in parallel for multistar objects in array

    Args:
        M (ndarray): Array of multistar objects.
        time (float): Time to run simulation
        nsave (int, optional): Number of points saved. Defaults to 1.
        obj (bool, optional): If object should be saved in memory or not. Defaults to True.
        savefile (bool, optional): If objects should be saved as output files or not. Defaults to False.
        folder (str, optional): Folder to save objects as files to. Defaults to None.
        parameterfunc (function, optional): Function to run on multistar object to get impact parameters. Defaults to None.
        verbose (bool, optional): If progress is printed as each simulation finishes. Defaults to False.
    
    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    def task_generator():
        for i, m in enumerate(M):
            yield (i, m, time, nsave, obj, savefile, folder, parameterfunc)

    total = len(M)
    start = T.time()
    with Pool() as pool:
        if verbose:
            print(f"Running {total} simulation(s) on {pool._processes} process(es)...", flush=True)
        results = pool.imap_unordered(run_multistar, task_generator())
        for done, (i, result, runtime) in enumerate(results, start=1):
            M[i] = result
            if verbose:
                elapsed = T.time() - start
                eta = elapsed / done * (total - done)
                print(f"[{done}/{total}] ({100*done/total:5.1f}%) simulation {i} finished in {time_formated(runtime)} | Elapsed: {time_formated(elapsed)} | ETA: {time_formated(eta)}")
    return M

def parallel(file, updates, time, nsave=1, obj=True, savefile=False, folder=None, timer=False,parameterfunc=None,verbose=False,overwrite=False,iscontinuation=False):
    """Creates and runs parallel simulations for array of multistar objects differing by updates.

    Args:
        file (str): .toml file name
        updates (ndarray): Array of dictionaries to update .toml file
        time (float): Time to run simulation
        nsave (int, optional): Number of points saved. Defaults to 1.
        obj (bool, optional): If object should be saved in memory or not. Defaults to True.
        savefile (bool, optional): If objects should be saved as output files or not. Defaults to False.
        folder (str, optional): Folder to save objects as files to. Defaults to None.
        timer (bool, optional): If time taken is printed. Defaults to False.
        parameterfunc (function, optional): Function to run on multistar object to get impact parameters. Defaults to None.
        verbose (bool, optional): If progress is printed as each simulation finishes. Defaults to False.
        overwrite (bool, optional): If existing files should be overwritten without asking. Defaults to False.
        iscontinuation (bool, optional): If simulation is a continuation of a previous run. Defaults to False.

    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    if timer:
        start = T.time()
    if savefile and not iscontinuation:
                if folder is not None:
                    Path(folder).mkdir(parents=True,exist_ok=True)
                if not overwrite and Path(("" if folder is None else folder+"/") + "updates.csv").exists():
                    raise FileExistsError(f"File {('' if folder is None else folder+'/') + 'updates.csv'} already exists. Set overwrite=True to overwrite existing files.")
                rows = []
                for i, variables in enumerate(updates):
                    row = {"index": i}
                    row.update(variables)
                    rows.append(row)
                df = pd.DataFrame(rows)
                name = ("" if folder is None else folder+"/") + "updates.csv"
                df.to_csv(name, index=False)
                inputs = {"file":file, "time":time, "nsave":nsave, "obj":obj, "parameterfunc":str(parameterfunc) if parameterfunc is not None else None, "timer":timer, "verbose":verbose}
                name = ("" if folder is None else folder + "/") + "inputs.json"
                with open(name, "w") as f:
                    json.dump(inputs, f, indent=4, default=str)
    M = parameter_sweep(file,updates)
    M = run_parallel(M,time,nsave=nsave,obj=obj,savefile=savefile,folder=folder,verbose=verbose)
    if timer:
        end = T.time()
        print(f"Time taken: {time_formated(end - start)}")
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

def time_formated(seconds):
    """Returns the input time in more readable format

    Args:
        seconds (float): Time in seconds.

    Returns:
        (str): Time in better formatting.
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        return f"{seconds/60:.2f}m"
    else:
        return f"{seconds/3600:.2f}h"

if __name__ == "__main__":
    updates = [{"inner orbit.an_km": 5},{"inner orbit.an_km": 6}]
    M = parallel("Itokawa.toml", updates, 3e10, obj=True,nsave=2,savefile=True,folder="test_parallel",timer=True,verbose=True)
    M_read, updates_read = load_multi_objects("test_parallel")
    '''
    for i in range(len(updates)):
        print(updates[i])
        M[i].plot3(track=0,trail=3e7,nsphere=12)
        plt.show()
        print(updates_read[i])
        M_read[i].plot3(track=0,trail=3e7,nsphere=12)
        plt.show()
        '''

