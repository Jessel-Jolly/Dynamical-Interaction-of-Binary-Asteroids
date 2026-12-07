import contextlib
import io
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
        runtime (float): Wall-clock time taken for this simulation in seconds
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

def run_parallel(M,time,nsave=1,obj=True,savefile=False,folder=None,parameterfunc=None,verbose=False,indices=None):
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
        indices (list, optional): Index of each object in M, used for file names and parameterfunc.
            Defaults to 0, 1, 2, ... (the position in M).

    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    if indices is None:
        indices = list(range(len(M)))
    position = {idx: k for k, idx in enumerate(indices)}  # index -> position in M

    def task_generator():
        for idx, m in zip(indices, M):
            yield (idx, m, time, nsave, obj, savefile, folder, parameterfunc)

    total = len(M)
    start = T.time()
    with Pool() as pool:
        if verbose:
            print(f"Running {total} simulation(s) on {pool._processes} process(es)...", flush=True)
        results = pool.imap_unordered(run_multistar, task_generator())
        for done, (i, result, runtime) in enumerate(results, start=1):
            M[position[i]] = result
            if verbose:
                elapsed = T.time() - start
                eta = elapsed / done * (total - done)
                print(f"[{done}/{total}] ({100*done/total:5.1f}%) simulation {i} finished in {time_formated(runtime)} | Elapsed: {time_formated(elapsed)} | ETA: {time_formated(eta)}", flush=True)
    return M

def parallel(file, updates, time, nsave=1, obj=True, savefile=False, folder=None, timer=False,parameterfunc=None,verbose=False,overwrite=False,iscontinuation=False,indices=None):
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
        indices (list, optional): Original index of each entry in updates. Only used for continuations,
            so files are saved under their original index. Defaults to 0, 1, 2, ...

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
    M = parameter_sweep(file,updates,silent=True)
    M = run_parallel(M,time,nsave=nsave,obj=obj,savefile=savefile,folder=folder,parameterfunc=parameterfunc,verbose=verbose,indices=indices)
    if timer:
        end = T.time()
        print(f"Time taken: {time_formated(end - start)}")
    return M

def parallel_continue(folder, parameterfunc=None):
    """Continues an interrupted parallel run by running only the simulations that have no saved .xz file.

    Args:
        folder (str): Folder of the original run (containing updates.csv, inputs.json and the .xz files).
        parameterfunc (function, optional): Function to run on multistar object to get impact parameters. Defaults to None

    Returns:
        M (ndarray): Multistar objects for the simulations that were run, in index order.
    """
    df = pd.read_csv(folder + "/updates.csv")
    with open(folder + "/inputs.json") as f:
        inputs = json.load(f)

    existing = {int(p.stem) for p in Path(folder).glob("*.xz") if p.stem.isdigit()}
    missing = [int(i) for i in df["index"] if int(i) not in existing]
    if not missing:
        print(f"All {len(df)} simulation(s) in {folder} are already saved. Nothing to run.")
        return []
    print(f"{len(existing)} of {len(df)} simulation(s) already saved. Running the remaining {len(missing)}: {missing}")

    if inputs.pop("parameterfunc", None) is not None and parameterfunc is None:
        print("Warning: the original run used a parameterfunc, but none was given to parallel_continue.")


    rows = df.set_index("index").loc[missing].to_dict("records")
    updates = [{k: v for k, v in row.items() if not pd.isna(v)} for row in rows]

    file = inputs.pop("file")
    time = inputs.pop("time")
    return parallel(file, updates, time, savefile=True, folder=folder, parameterfunc=parameterfunc,
                    iscontinuation=True, indices=missing, **inputs)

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
    M = parallel("Itokawa.toml", updates, 3e10, obj=True,nsave=2,savefile=True,folder="test_parallel",timer=True,verbose=True,overwrite=True)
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
