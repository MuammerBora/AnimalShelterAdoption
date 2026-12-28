"""
Shared preprocessing for all models (fitted INSIDE each training fold).

    from src.preprocessing import make_preprocessor
    pre = make_preprocessor(scale=True)    # logistic regression
    pre = make_preprocessor(scale=False)   # decision tree
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import NUMERIC_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES

MIN_CATEGORY_COUNT = 100  # rare category limit


def make_preprocessor(scale=False):
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]  # missing -> median
    if scale:
        numeric_steps.append(("scale", StandardScaler()))  # mean 0, sd 1

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),  # missing -> most frequent
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",  # unseen -> infrequent
                                 min_frequency=MIN_CATEGORY_COUNT,      # group rare ones
                                 sparse_output=False)),
    ])
    binary = SimpleImputer(strategy="most_frequent")  # missing 0/1 values

    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("bin", binary, BINARY_FEATURES),
    ], verbose_feature_names_out=True)
