import pytest

from utils import scheduling


def pytest_configure(config):
    config.addinivalue_line('markers', 'real_seed_sizing: run the real GPU seed-count probe')


@pytest.fixture(autouse=True)
def no_gpu_seed_probe(request, monkeypatch):
    """Comparison tests never probe a real GPU for seed counts: each algorithm keeps its minimum."""
    if request.node.get_closest_marker('real_seed_sizing') is None:
        monkeypatch.setattr(scheduling, 'seeds_to_fill', lambda jobs, low, *args, **kwargs: low)
