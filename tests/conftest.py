import pytest

from e01 import inference as I
from e01 import world as W


@pytest.fixture(scope="session")
def small_bank():
    full = W.structured_bank()
    # every 9th grammar candidate plus the programs that reach each niche (found structurally, not by outcome)
    prog_a = (W.LEFT, W.LEFT, W.FORWARD, W.FORWARD, W.LEFT, W.FORWARD, W.FORWARD, W.RIGHT, W.FORWARD, W.PICKUP)
    prog_b = (W.LEFT, W.LEFT, W.FORWARD, W.FORWARD, W.RIGHT, W.FORWARD, W.FORWARD, W.LEFT, W.FORWARD, W.PICKUP)
    bank = full[::9]
    for p in (prog_a, prog_b):
        assert p in full
        if p not in bank:
            bank.append(p)
    return bank


@pytest.fixture(scope="session")
def S_hidden(small_bank):
    return I.build_support(W.HIDDEN, small_bank)


@pytest.fixture(scope="session")
def S_visible(small_bank):
    return I.build_support(W.VISIBLE, small_bank)
