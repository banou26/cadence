import pytest
import torch


@pytest.fixture(scope='session')
def device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


@pytest.fixture
def layers_on(monkeypatch):
    """'auto' with the layered kind switched on (`cli.AUTO_LAYERS`), as it was up to 7 Dec 2026: the tests of what was
    learned about layered shots, which 'auto' no longer reaches by default."""
    monkeypatch.setattr('cadence.cli.AUTO_LAYERS', True)
