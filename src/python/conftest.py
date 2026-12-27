import os
import pytest


@pytest.fixture(scope="session", autouse=True)
def _own_cwd(tmp_path_factory):
    """Each pytest(-xdist) worker in its own working directory: tests write fixed names (Vq0.h5, svo_ir.mbpt.h5) there."""
    os.chdir(tmp_path_factory.mktemp("cwd"))
