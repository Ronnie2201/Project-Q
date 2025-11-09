import pandas as pd
import numpy as np
from trainmodel import preprocessing

def test_clean_data_removes_na_and_unnamed():
    df = pd.DataFrame({
        "A": [1, 2, None],
        "Unnamed: 0": [1, 2, 3]
    })
    cleaned = preprocessing.clean_data(df)
    assert cleaned.isnull().sum().sum() == 0
    assert "Unnamed: 0" not in cleaned.columns

def test_feature_engineering_adds_ma():
    df = pd.DataFrame({"price": [1, 2, 3, 4, 5]})
    engineered = preprocessing.feature_engineering(df)
    assert "price_ma_3" in engineered.columns
    assert not engineered["price_ma_3"].isnull().any()

def test_scale_features_scales_numeric():
    df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
    scaled = preprocessing.scale_features(df)
    assert abs(scaled.mean()).max() < 1e-6
