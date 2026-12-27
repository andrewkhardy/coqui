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
"""
Impurity checkpoint I/O of the DMFT package (coqui.dmft.io). Serial; run from outside the
repository: python -m pytest <this file> -v
"""
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")

import numpy as np
from h5 import HDFArchive
from coqui.dmft.io import save_impurities, update_impurity_results_from_chkpt


def _results(marker):
    return {'Sigma_infty': [np.full((1, 1), marker)], 'Sigma_iw_data': [np.zeros((3, 1, 1))],
            'Pi_iw_data': [np.zeros((2, 1, 1))], 'density': float(marker)}


def test_save_and_reload(tmp_path):
    """save_impurities writes results/ of each impurity of an iteration; update_impurity_results_from_chkpt
    reads the iteration of dmft/final_iter back into the result dicts and returns it."""
    h5 = str(tmp_path / "chk.h5")
    with HDFArchive(h5, 'w') as ar:
        ar.create_group("dmft")
        assert save_impurities(ar["dmft"], impurity_results=[_results(1.0), _results(2.0)], iteration=0) == 0
        save_impurities(ar["dmft"], impurity_results=[_results(3.0), _results(4.0)], iteration=1)
        ar["dmft"]["final_iter"] = 1
    loaded = [{}, {}]
    assert update_impurity_results_from_chkpt(loaded, h5) == 1
    assert loaded[0]['density'] == 3.0 and loaded[1]['density'] == 4.0
    assert np.allclose(loaded[1]['Sigma_infty'][0], 4.0)



def test_impurities_kept_apart(tmp_path):
    """Each impurity gets its own stored keys only: one impurity's optional key does not reach another."""
    h5 = str(tmp_path / "chk.h5")
    second = _results(2.0)
    del second['density']
    with HDFArchive(h5, 'w') as ar:
        ar.create_group("dmft")
        save_impurities(ar["dmft"], impurity_results=[_results(1.0), second], iteration=0)
        ar["dmft"]["final_iter"] = 0
    loaded = [{}, {}]
    update_impurity_results_from_chkpt(loaded, h5)
    assert loaded[0]['density'] == 1.0 and 'density' not in loaded[1]
    assert np.allclose(loaded[1]['Sigma_infty'][0], 2.0)

def test_required_keys(tmp_path):
    """A results dict without Sigma_imp or Pi_imp is refused."""
    with HDFArchive(str(tmp_path / "chk.h5"), 'w') as ar:
        ar.create_group("dmft")
        bad = _results(1.0)
        del bad['Pi_iw_data']
        with pytest.raises(KeyError):
            save_impurities(ar["dmft"], impurity_results=[bad], iteration=0)
