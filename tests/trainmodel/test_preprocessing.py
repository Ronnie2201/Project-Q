import pandas as pd
from trainmodel import preprocessing as prep

def test_preprocess_data_basic():
    df = pd.DataFrame({
        "feature1": [1, 2, None, 4],
        "feature2": [4, None, 6, 8],
        "target": [0, 1, 0, 1]
    })
    processed = prep.preprocess_data(df)
    assert "feature_ratio" in processed.columns
    assert processed.isnull().sum().sum() == 0

def test_preprocess_empty_df():
    df = pd.DataFrame()
    processed = prep.preprocess_data(df)
    assert processed.empty
