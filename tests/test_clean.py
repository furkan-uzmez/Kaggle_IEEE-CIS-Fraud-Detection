import pandas as pd
from ieee_fraud.data.clean import structural_clean, drop_constant_columns


def test_structural_clean_does_not_impute_medians():
    df = pd.DataFrame({"a": [1.0, None, 3.0], "TransactionID": [1, 2, 3]})
    out = structural_clean(df)
    assert out["a"].isna().sum() == 1  # still missing


def test_drop_constant_columns():
    df = pd.DataFrame({"const": [1, 1, 1], "vary": [1, 2, 3]})
    out = drop_constant_columns(df, exclude=["const"])  # exclude keeps protected cols if desired
    assert "const" in out.columns
    # default: drop columns with nunique <= 1 among non-excluded
    out2 = drop_constant_columns(df, exclude=[])
    assert "const" not in out2.columns
    assert "vary" in out2.columns
