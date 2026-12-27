"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""
import triqs.utility.mpi as mpi
from h5 import HDFArchive
import numpy as np
from coqui import app_log


def on_master(f, *args):
    """``f(*args)`` on the master rank, broadcast; an exception there is raised on every rank."""
    out = None
    if mpi.is_master_node():
        try:
            out = f(*args)
        except Exception as e:
            out = e
    out = mpi.bcast(out)
    if isinstance(out, Exception):
        raise out
    return out


def print_title_box(name, box_width=19):
    top_left = '╔'
    top_right = '╗'
    bottom_left = '╚'
    bottom_right = '╝'
    horizontal = '═'
    vertical = '║'

    title = f"{vertical}{name.center(box_width - 2)}{vertical}"
    top_border = f"{top_left}{horizontal * (box_width - 2)}{top_right}"
    bottom_border = f"{bottom_left}{horizontal * (box_width - 2)}{bottom_right}"

    app_log(1, "\n"+top_border)
    app_log(1, title)
    app_log(1, bottom_border+"\n")


def save_impurities(dmft_grp, *, impurity_results, impurity_index=-1, iteration=-1):
    """
    Write ``impurity_results`` (one dict of arrays per impurity) to
    ``dmft_grp/iter{iteration}/impurity_{i}/results`` key by key; ``impurity_index`` selects one entry
    (-1: all), ``iteration`` -1 means ``final_iter + 1`` of ``dmft_grp`` (1 without it). The restart
    marker ``final_iter`` is the caller's to write. Returns the iteration written.
    """
    if iteration == -1:
        if "final_iter" in dmft_grp.keys():
            iteration = dmft_grp["final_iter"] + 1
        elif "final_iteration" in dmft_grp.keys():
            # backward compatibility
            # TODO remove it
            iteration = dmft_grp["final_iteration"]
        else:
            iteration = 1

    num_impurities = len(impurity_results)
    if impurity_index == -1:
        impurity_list = np.arange(num_impurities)
    else:
        if impurity_index < 0 or impurity_index >= num_impurities:
            raise ValueError(f"impurity_index {impurity_index} is out of range [-1, {num_impurities}).")
        impurity_list = [impurity_index]
    if f"iter{iteration}" not in dmft_grp.keys():
        dmft_grp.create_group(f"iter{iteration}")
    iter_grp = dmft_grp[f"iter{iteration}"]

    for imp_i in impurity_list:
        if f"impurity_{imp_i}" not in iter_grp.keys():
            iter_grp.create_group(f"impurity_{imp_i}")
        _write_impurity_results(iter_grp[f"impurity_{imp_i}"], impurity_results[imp_i])

    return iteration


_REQUIRED_RESULT_KEYS = ('Sigma_infty', 'Sigma_iw_data', 'Pi_iw_data')


def _write_impurity_results(h5_grp, impurity_results):
    """
    Update ``results/`` of ``h5_grp`` with impurity results, key by key: a key of the dict
    replaces the stored one, a key whose value is None is removed from the group (h5 cannot
    store None, and a stored value would belong to another solve), and a stored key the dict
    does not name is kept. Sigma_imp and Pi_imp are required.
    """
    if "results" not in h5_grp.keys():
        h5_grp.create_group("results")
    res_grp = h5_grp["results"]
    missing = [key for key in _REQUIRED_RESULT_KEYS if impurity_results.get(key) is None]
    if missing:
        raise KeyError(f"io::_write_impurity_results: missing required result key(s) {missing}")
    for key, value in impurity_results.items():
        if value is not None:
            res_grp[key] = value
        elif key in res_grp.keys():
            del res_grp[key]


def update_impurity_results_from_chkpt(impurity_results, h5_filename, iteration=-1):
    """
    Update impurity solver results from a checkpoint file.

    Parameters
    ----------
    impurity_results : list of dict
        A list of dictionaries containing the current solver results for each impurity.
        This will be updated with the data read from the checkpoint file.
    h5_filename : str
        Path to the HDF5 checkpoint file.
    iteration : int, optional
        The DMFT iteration to read from the checkpoint file. If -1, the function
        attempts to determine the most recent iteration automatically. Default is -1.

    Returns
    -------
    int
        The iteration number from which the results were updated.

    Raises
    ------
    RuntimeError
        If no valid DMFT iteration is found in the checkpoint file.

    Notes
    -----
    - If the specified iteration does not exist, the function automatically falls back
      to the previous iteration.
    - The function ensures that the checkpoint file is complete and not corrupted.
    - The master rank reads; an error there is raised on every rank.
    """
    iteration, results = on_master(_read_impurity_results, len(impurity_results), h5_filename, iteration)
    for res, r in zip(impurity_results, results):
        res.update(r)
    return iteration


def _read_impurity_results(n_impurities, h5_filename, iteration):
    """The iteration read and its results/ of impurities 0..n_impurities-1, one dict each."""
    with HDFArchive(h5_filename, 'r') as ar:
        if iteration == -1:
            if "final_iter" in ar["dmft"].keys():
                iteration = ar["dmft"]["final_iter"]
            else:
                # backward compatibility
                iteration = ar["dmft"]["final_iteration"]
        try:
            _ = ar[f'dmft/iter{iteration}/impurity_0/results']
        except KeyError:
            # automatically go to the previous iteration if the current one does not exist
            app_log(1, 
                f"[Warning] Path 'dmft/iter{iteration}/impurity_0/results' "
                f"not found in checkpoint file '{h5_filename}'.\n"
                f"→ Falling back to the previous iteration: iter{iteration-1}.\n"
            )
            iteration -= 1
        if iteration < 0:
            raise RuntimeError(
                f"[Error] No valid DMFT iteration found in '{h5_filename}'.\n"
                f"Expected path 'dmft/iter*/impurity_0/results' but none exist.\n"
                f"Ensure the checkpoint file is complete and not corrupted."
            )

        app_log(1, 
            f"Loading impurity results from checkpoint '{h5_filename}' "
            f"at DMFT iteration {iteration}.\n"
        )
        return iteration, [read_all_keys(ar[f'dmft/iter{iteration}/impurity_{i}/results'])
                           for i in range(n_impurities)]


def read_all_keys(h5_grp):
    output = {}
    for key in h5_grp.keys():
        output[key] = h5_grp[key]
    return output

