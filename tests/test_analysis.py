import numpy as np
import pandas as pd

from xai_shift.analysis import _paired_wilcoxon


def test_paired_wilcoxon_uses_seed_as_inference_unit():
    index = pd.MultiIndex.from_product(
        [[7, 19, 42], ["a", "b"]], names=["seed", "condition"]
    )
    low = pd.Series(np.zeros(6), index=index)
    high = pd.Series([1.0, 3.0, 2.0, 4.0, 3.0, 5.0], index=index)

    result = _paired_wilcoxon(low, high)

    assert result["n"] == 3
    assert result["paired_cells"] == 6
    assert result["inference_unit"] == "seed"
    assert np.isclose(result["mean_difference"], 3.0)
    assert np.isclose(result["p_value"], 0.25)


def test_paired_wilcoxon_handles_identical_endpoints():
    index = pd.Index([7, 19, 42], name="seed")
    values = pd.Series([0.2, 0.3, 0.4], index=index)

    result = _paired_wilcoxon(values, values)

    assert result["p_value"] == 1.0
    assert result["mean_difference"] == 0.0
