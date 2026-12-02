import pytest

from tests.run_helpers import build_dataset


@pytest.fixture(scope="session")
def dataset_path(tmp_path_factory):
    return build_dataset(tmp_path_factory.mktemp("dws"))


@pytest.fixture(scope="session")
def rows(dataset_path):
    from dwsrun.dataset import load_rows
    return load_rows(str(dataset_path))
