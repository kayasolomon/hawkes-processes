from __future__ import annotations

import pytest


@pytest.fixture
def hand_params() -> tuple[float, float, float]:
    """(mu, alpha, beta) used in every hand calculation: 0.5, 0.3, 2.0."""
    return 0.5, 0.3, 2.0
