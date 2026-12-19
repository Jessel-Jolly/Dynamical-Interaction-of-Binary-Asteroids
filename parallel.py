
import contextlib
import json
import pickle
import time as T
from multiprocessing import Pool
from pathlib import Path
 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from multistar import multi

from impact import parameteroutput
from run import parameter_sweep
 
 
def flatten_output(result):
    """Turns whatever parameterfunc returned into a flat dictionary of single values (one record).
 
    Args:
        result: Return value of parameterfunc.
 
    Returns:
        flat (dict): Column name -> single value, or None if result is None.
    """
    if result is None:
        return None
    if not isinstance(result, dict):
        if isinstance(result, (list, tuple)):
            result = {f"value_{k}": v for k, v in enumerate(result)}
        else:
            result = {"value": result}
    flat = {}
    for key, val in result.items():
        arr = np.asarray(val)
        if arr.ndim == 0:
            flat[key] = val
        else:
            for k, x in enumerate(arr.ravel()):
                flat[f"{key}_{k}"] = x
    return flat
 
def run_multistar(args):
    """ Runs single multistar object and can save to a file or return empty for memory saving.
 
    Args:
        args (list): List containing index, multistar object and other optional arguments to run.
 
    Returns:
        i (int): Index in array
        m (multistar): Multistar object
        runtime (float): Wall-clock time taken for this simulation in seconds
        output (dict): Flattened return value of parameterfunc (None if there was no parameterfunc
            or it returned nothing)
    """
    i, m, time, nsave, obj, savefile, folder, parameterfunc = args
    start = T.time()
    if nsave is None:
        m.rund(time)
    else:
        m.rund(time,nsave=nsave)
    output = None
    if parameterfunc is not None:
        output = flatten_output(parameterfunc(m))
    if savefile:
        name = ("" if folder is None else folder+"/") + str(i) + ".xz"
        m.save(name)
    runtime = T.time() - start
    if obj:
        return i, m, runtime, output
    return i, None, runtime, output
 
def parameters_jsonl_path(folder):
    """Path of the append-only log storing parameterfunc results (one JSON line per simulation)."""
    return ("" if folder is None else folder+"/") + "parameters.jsonl"
 
def json_default(o):
    """Lets json.dumps handle numpy arrays and numpy numbers."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")
 
def compact_path(folder):
    """Path of the single file used to store all simulations when compact=True."""
    return ("" if folder is None else folder+"/") + "compact.pkl"
 
def iter_compact(path):
    """Reads a compact file one record at a time without unpickling the multistar objects.
 
    Stops quietly at a truncated final record (e.g. if a run was killed while writing).
 
    Args:
        path (str): Path of the compact file.
 
    Returms:
        i (int): Simulation index.
        blob (bytes): Pickled multistar object (use pickle.loads to get the object).
        end (int): File offset just after this record, i.e. the end of the last complete record so far.
    """
    with open(path, "rb") as f:
        while True:
            try:
                i, blob = pickle.load(f)
            except (EOFError, pickle.UnpicklingError):
                break
            yield i, blob, f.tell()
 
def run_parallel(M,time,nsave=1,obj=True,savefile=False,folder=None,parameterfunc=None,verbose=False,indices=None,compact=False,append=False):
    """Runs simulation in parallel for multistar objects in array
 
    Args:
        M (ndarray): Array of multistar objects.
        time (float): Time to run simulation
        nsave (int, optional): Number of points saved. Defaults to 1.
        obj (bool, optional): If object should be saved in memory or not. Defaults to True.
        savefile (bool, optional): If objects should be saved as output files or not. Defaults to False.
        folder (str, optional): Folder to save objects as files to. Defaults to None.
        parameterfunc (function, optional): Function called as parameterfunc(i, m, folder) after each simulation finishes.
            If it returns a dict (or a list, tuple or single value), the values are appended to parameters.jsonl
            in the folder, one JSON line per simulation with its index. Must be defined at the top level of a module so it can be
            pickled (no lambdas). Defaults to None.
        verbose (bool, optional): If progress is printed as each simulation finishes. Defaults to False.
        indices (list, optional): Index of each object in M, used for file names and parameterfunc.
            Defaults to 0, 1, 2, ... (the position in M).
        compact (bool, optional): If savefile is True, write every object to a single file (compact.pkl) as
            it finishes, instead of one .xz file each. Works with obj=False (objects are dropped after writing).
            Defaults to False.
        append (bool, optional): If compact, add to the existing compact file instead of replacing it.
            Used when continuing a previous run. Defaults to False.
 
    Returns:
        M (ndarray): Array of multistar objects after simulation.
    """
    if indices is None:
        indices = list(range(len(M)))
    position = {idx: k for k, idx in enumerate(indices)}
 
    use_compact = compact and savefile
    worker_obj = obj or use_compact
    worker_savefile = savefile and not use_compact
 
    def task_generator():
        for idx, m in zip(indices, M):
            yield (idx, m, time, nsave, worker_obj, worker_savefile, folder, parameterfunc)
 
    total = len(M)
    start = T.time()
    param_path = parameters_jsonl_path(folder)
    needs_newline = False
    if parameterfunc is not None:
        if folder is not None:
            Path(folder).mkdir(parents=True,exist_ok=True)
        # If a previous run was killed mid-write the last line has no newline; new records must not be glued onto it
        if append and Path(param_path).exists() and Path(param_path).stat().st_size > 0:
            with open(param_path, "rb") as fh:
                fh.seek(-1, 2)
                needs_newline = fh.read(1) != b"\n"
    out = open(compact_path(folder), "ab" if append else "wb") if use_compact else contextlib.nullcontext()
    param_log = open(param_path, "a" if append else "w", encoding="utf-8") if parameterfunc is not None else contextlib.nullcontext()
    with out as f, param_log as p_f, Pool() as pool:
        if needs_newline:
            p_f.write("\n")
        if verbose:
            print(f"Running {total} simulation(s) on {pool._processes} process(es)...", flush=True)
        results = pool.imap_unordered(run_multistar, task_generator())
        for done, (i, result, runtime, output) in enumerate(results, start=1):
            if output is not None:
                p_f.write(json.dumps({"index": int(i), **output}, default=json_default) + "\n")
                p_f.flush()
            if use_compact:
                pickle.dump((i, pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL)), f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
            M[position[i]] = result if obj else None
            if verbose:
                elapsed = T.time() - start
                eta = elapsed / done * (total - done)
                print(f"[{done}/{total}] ({100*done/total:5.1f}%) simulation {i} finished in {time_formated(runtime)} | Elapsed: {time_formated(elapsed)} | ETA: {time_formated(eta)}", flush=True)
    return M
 
def parallel(file, updates, time, nsave=1, obj=True, savefile=False, folder=None, timer=False,parameterfunc=None,verbose=False,overwrite=False,iscontinuation=False,indices=None,compact=False):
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
        parameterfunc (function, optional): Function called as parameterfunc(i, m, folder) after each simulation finishes.
            If it returns a dict (or a list, tuple or single value), the values are appended to parameters.jsonl
            in the folder, one JSON line per simulation with its index. Must be defined at the top level of a module so it can be
            pickled (no lambdas). Defaults to None.
        verbose (bool, optional): If progress is printed as each simulation finishes. Defaults to False.
        overwrite (bool, optional): If existing files should be overwritten without asking. Defaults to False.
        iscontinuation (bool, optional): If simulation is a continuation of a previous run. Defaults to False.
        indices (list, optional): Original index of each entry in updates. Only used for continuations,
            so files are saved under their original index. Defaults to 0, 1, 2, ...
        compact (bool, optional): If savefile is True, saves all objects in a single file (compact.pkl) as they
            finish, rather than one .xz file each. Defaults to False.
 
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
                inputs = {"file":file, "time":time, "nsave":nsave, "obj":obj, "parameterfunc":str(parameterfunc) if parameterfunc is not None else None, "timer":timer, "verbose":verbose, "compact":compact}
                name = ("" if folder is None else folder + "/") + "inputs.json"
                with open(name, "w") as f:
                    json.dump(inputs, f, indent=4, default=str)
    M = parameter_sweep(file,updates,silent=True)
    M = run_parallel(M,time,nsave=nsave,obj=obj,savefile=savefile,folder=folder,parameterfunc=parameterfunc,verbose=verbose,indices=indices,compact=compact,append=iscontinuation)
    if timer:
        end = T.time()
        print(f"Time taken: {time_formated(end - start)}")
    return M
 
def parallel_continue(folder, parameterfunc=None):
    """Continues an interrupted parallel run by running only the simulations that have no saved result.
 
    Works for both the one-.xz-file-per-simulation format and compact=True (the format is read from inputs.json).
 
    Args:
        folder (str): Folder of the original run (containing updates.csv, inputs.json and the saved results).
        parameterfunc (function, optional): Same function as the original run used (see parallel). New lines are added
            to the existing parameters.jsonl. Defaults to None
 
    Returns:
        M (ndarray): Multistar objects for the simulations that were run, in index order.
    """
    df = pd.read_csv(folder + "/updates.csv")
    with open(folder + "/inputs.json") as f:
        inputs = json.load(f)
 
    if inputs.get("compact", False):
        path = compact_path(folder)
        existing = set()
        good_end = 0
        if Path(path).exists():
            for i, _, end in iter_compact(path):
                existing.add(i)
                good_end = end
            if Path(path).stat().st_size > good_end:
                with open(path, "r+b") as f:
                    f.truncate(good_end)
    else:
        existing = {int(p.stem) for p in Path(folder).glob("*.xz") if p.stem.isdigit()}
    missing = [int(i) for i in df["index"] if int(i) not in existing]
    if not missing:
        print(f"All {len(df)} simulation(s) in {folder} are already saved. Nothing to run.")
        return []
    print(f"{len(existing)} of {len(df)} simulation(s) already saved. Running the remaining {len(missing)}")
 
    if inputs.pop("parameterfunc", None) is not None and parameterfunc is None:
        print("Warning: the original run used a parameterfunc, but none was given to parallel_continue.")
 
 
    rows = df.set_index("index").loc[missing].to_dict("records")
    updates = [{k: v for k, v in row.items() if not pd.isna(v)} for row in rows]
 
    file = inputs.pop("file")
    time = inputs.pop("time")
    return parallel(file, updates, time, savefile=True, folder=folder, parameterfunc=parameterfunc,
                    iscontinuation=True, indices=missing, **inputs)
 
def check_progress(folder):
    """Prints how many simulations in a folder are finished and how many are left. Works for both save formats.
 
    Args:
        folder (str): Folder of the run (containing updates.csv and the saved results).
 
    Returns:
        done (list): Indices of simulations that are saved.
        remaining (list): Indices of simulations that are not saved yet.
    """
    df = pd.read_csv(folder + "/updates.csv")
    saved = {int(p.stem) for p in Path(folder).glob("*.xz") if p.stem.isdigit()}
    Compact_path = Path(compact_path(folder))
    if Compact_path.exists():
        saved |= {i for i, _, _ in iter_compact(Compact_path)}
    indices = [int(i) for i in df["index"]]
    done = [i for i in indices if i in saved]
    remaining = [i for i in indices if i not in saved]
    print(f"{len(done)} of {len(indices)} simulation(s) finished ({100*len(done)/len(indices):.1f}%), {len(remaining)} left.")
    return done, remaining
 
def compact_files(folder):
    """Combines all the <index>.xz files in a folder into a single compact.pkl file, then deletes the .xz files.
 
    Loads one object at a time so RAM use stays low. The .xz files are only deleted after the new file has
    been written and checked, and inputs.json is updated so parallel_continue and load_multi_objects(compact=True)
    work on the folder afterwards.
 
    Args:
        folder (str): Folder containing the .xz files.
    """
    folder_path = Path(folder)
    target = Path(compact_path(folder))
    if target.exists():
        raise FileExistsError(f"{target} already exists. Move or delete it before compacting.")
    files = sorted((p for p in folder_path.glob("*.xz") if p.stem.isdigit()), key=lambda p: int(p.stem))
    if not files:
        print(f"No .xz files found in {folder}. Nothing to compact.")
        return
 
    tmp = target.with_name(target.name + ".tmp")
    with open(tmp, "wb") as f:
        for n, p in enumerate(files, start=1):
            m = multi(str(p))
            pickle.dump((int(p.stem), pickle.dumps(m, protocol=pickle.HIGHEST_PROTOCOL)), f, protocol=pickle.HIGHEST_PROTOCOL)
            del m
            print(f"[{n}/{len(files)}] compacted {p.name}", flush=True)
 
    written = sorted(i for i, _, _ in iter_compact(tmp))
    if written != [int(p.stem) for p in files]:
        tmp.unlink()
        raise RuntimeError("Compacted file did not contain every simulation. No .xz files were deleted.")
    tmp.replace(target)
 
    inputs_path = folder_path / "inputs.json"
    if inputs_path.exists():
        with open(inputs_path) as f:
            inputs = json.load(f)
        inputs["compact"] = True
        with open(inputs_path, "w") as f:
            json.dump(inputs, f, indent=4, default=str)
 
    for p in files:
        p.unlink()
    print(f"Compacted {len(files)} file(s) into {target} and deleted the .xz files.")
 
def load_parameters(folder):
    """Loads the results of parameterfunc from parameters.jsonl into a DataFrame.
 
    Lines that cannot be read (e.g. one cut off when a run was killed) are skipped. If an index appears
    more than once, the last line is used.
 
    Args:
        folder (str): Folder of the run.
 
    Returns:
        df (DataFrame): One row per simulation sorted by index, with "index" as the first column
            (matches the index column of updates.csv). Empty if there are no records.
    """
    path = Path(parameters_jsonl_path(folder))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Was the run made with a parameterfunc?")
    records = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and "index" in row:
                records[int(row["index"])] = row
    if not records:
        return pd.DataFrame(columns=["index"])
    df = pd.DataFrame([records[i] for i in sorted(records)])
    return df[["index"] + [c for c in df.columns if c != "index"]]
 
def load_multi_objects(folder, load_updates=True,array=False):
    """Loads multistar objects and the csv with updates.
 
    Args:
        folder (str): Folder containing files
        load_updates (bool, optional): If updates is loaded in as well.
        array (bool, optional): If updates is returned as an array or array of disctionaries. Default is False.
 
    Returns:
        M (ndarray): Array of multistar objects after simulation.
        updates (ndarray): Array of dictionaries that were used to update .toml file. (Only if array = False)
        update_values (ndarray): Value of updates in same order as M. (Only if array = True)
        keys (ndarray): Keys of updates. (Only if array = True)
    """
    base_dir = "." if folder is None else folder
    updates = []
 
    if load_updates:
        df = pd.read_csv(Path(base_dir) / "updates.csv")
        updates = [df.iloc[i].drop("index").to_dict() for i in range(len(df))]
 
    c_path = Path(compact_path(folder))
    if c_path.is_file():
        objects = {i: pickle.loads(blob) for i, blob, _ in iter_compact(c_path)}
        order = range(len(df)) if load_updates else sorted(objects)
        M = [objects.get(i) for i in order]
        if any(m is None for m in M):
            print(
                "Warning: some simulations are missing from the compact file "
                "(missing entries are None). Use parallel_continue to finish them."
            )
        if load_updates:
            if array:
                keys = list(updates[0].keys())
                update_values = np.array([[u[key] for key in keys] for u in updates])
                return M, update_values, keys
            else:
                return M, updates
        else:
            return M
 
    M = []
    count = len(df) if load_updates else len(list(Path(base_dir).glob("*.xz")))
    for i in range(count):
        filename = str(Path(base_dir) / f"{i}.xz")
        M.append(multi(filename))
 
    return (M, updates) if load_updates else M
 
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

def evaluate_parameterfunc(folder, parameterfunc, overwrite=False):
    """Evaluates parameterfunc and outputs it for all simulated multistar objects in a folder

    Args:
        folder (str): Folder containing multistar objects.
        parameterfunc (func): Function to evaluate for each multistar object.
        overwrite (bool, optional): Whether to overwrite existing results. Defaults to False.
    """
    
    M = load_multi_objects(folder, load_updates=False)

    path = Path(parameters_jsonl_path(folder))
    if path.exists() and not overwrite:
        raise FileExistsError(f"{str(path)} exists, set overwrite = True")
    with open(path, "w", encoding="utf-8") as f:
        for i, m in enumerate(M):
            if m is not None:
                output = {'index': i}
                output.update(flatten_output(parameterfunc(m)))
                f.write(json.dumps(output)+"\n")
            
            
        
            
 
if __name__ == "__main__":
    updates = [{"inner orbit.an_km": 5},{"inner orbit.an_km": 6}]
    M = parallel("Itokawa.toml", updates, 3e10, obj=True,nsave=2,savefile=True,folder="test_parallel",timer=True,verbose=True,overwrite=True,parameterfunc=parameteroutput)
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