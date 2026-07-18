import pandas as pd
import pytest
from ieee_fraud.data.split import time_ordered_split, assert_no_id_overlap


def test_time_ordered_split_is_chronological():
    df = pd.DataFrame({
        "TransactionID": range(10),
        "TransactionDT": list(range(10)),
        "isFraud": [0, 1] * 5,
    })
    parts = time_ordered_split(
        df,
        time_col="TransactionDT",
        id_col="TransactionID",
        train_frac=0.6,
        val_frac=0.2,
        test_frac=0.2,
    )
    train_ids, val_ids, test_ids = parts["train"], parts["validation"], parts["test"]
    train_max = df.set_index("TransactionID").loc[train_ids, "TransactionDT"].max()
    val_min = df.set_index("TransactionID").loc[val_ids, "TransactionDT"].min()
    assert train_max <= val_min


def test_overlap_assert_raises():
    with pytest.raises(AssertionError):
        assert_no_id_overlap({
            "train": pd.Series([1, 2]),
            "validation": pd.Series([2, 3]),
        })
