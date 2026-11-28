import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def toy():
    """Small time-ordered dataset with known problems in known columns."""
    rng = np.random.default_rng(0)
    n = 200
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i:03d}" for i in range(6)])
    X["f001"] = 5.0                       # constant
    X.loc[: n * 0.7, "f002"] = np.nan     # 70% missing
    X["f003"] = X["f000"]                 # exact duplicate of f000
    X["f005"] = X["f000"].sample(frac=1, random_state=1).to_numpy()  # same values, other order
    y = (rng.random(n) < 0.15).astype(int)
    X.loc[y == 1, "f004"] += 2.0          # informative signal
    ids = pd.DataFrame({
        "wafer_id": [f"W{i:04d}" for i in range(n)],
        "timestamp": pd.date_range("2008-07-01", periods=n, freq="h"),
        "fail": y,
    })
    return pd.concat([ids, X], axis=1)
