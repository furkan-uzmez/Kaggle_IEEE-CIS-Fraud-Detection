import pandas as pd
from ieee_fraud.data.load import join_transaction_identity, add_identity_coverage_flag


def test_left_join_keeps_all_transactions():
    tr = pd.DataFrame({"TransactionID": [1, 2, 3], "TransactionDT": [10, 20, 30], "isFraud": [0, 1, 0]})
    ident = pd.DataFrame({"TransactionID": [1], "DeviceType": ["mobile"]})
    out = join_transaction_identity(tr, ident)
    assert len(out) == 3
    assert out.loc[out["TransactionID"] == 1, "DeviceType"].iloc[0] == "mobile"
    assert pd.isna(out.loc[out["TransactionID"] == 2, "DeviceType"].iloc[0])


def test_identity_coverage_flag():
    df = pd.DataFrame({"TransactionID": [1, 2], "DeviceType": ["mobile", None]})
    out = add_identity_coverage_flag(df, identity_cols=["DeviceType"])
    assert out["has_identity"].tolist() == [True, False]
