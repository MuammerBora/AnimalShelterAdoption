# Guide for Notebook 3: Logistic Regression (Hayrunnisa Gökduman)

Notebook name: `HayrunnisaGokduman_23040102066_PawPredict_FEE308_3.ipynb`

The comparison notebook (Notebook 4) reads your results automatically **if you use the shared code and save
the files below**. Notebook 2 (decision tree) has the same structure and can be used as a reference.

## 1. Use the shared code (same data, same test set, same folds)

```python
from src.data import build_dataset, split_train_test, FEATURES, TARGET, GROUP, RANDOM_STATE
from src.preprocessing import make_preprocessor
from sklearn.model_selection import StratifiedGroupKFold

df = build_dataset()
train, test = split_train_test(df)                       # same test set as the tree
X_train, y_train, g_train = train[FEATURES], train[TARGET], train[GROUP]
X_test, y_test = test[FEATURES], test[TARGET]

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)  # same folds
pre = make_preprocessor(scale=True)                      # scaling ON for logistic regression
```

Always pass `groups=g_train` to `cross_validate`, `GridSearchCV.fit` and `cross_val_predict`.
Use the same `scoring` dictionary as Notebook 2 (accuracy, precision, recall, f1, roc_auc).

## 2. Suggested steps

1. Baseline (`DummyClassifier(strategy="most_frequent")`): optional, the tree notebook already saves it.
2. Pipeline: `make_preprocessor(scale=True)` + `LogisticRegression(max_iter=2000)`.
3. Tune `C` (e.g. 0.001, 0.01, 0.1, 1, 10, 100) with `GridSearchCV(..., refit="f1")` on the training data.
4. Threshold check on out-of-fold training predictions (as in Notebook 2, section 9).
5. Fit on all training data, evaluate **once** on the test set.
6. Interpretation: the largest positive and negative coefficients.
7. Subgroup check by `animal_type`.

## 3. Files to save in `results/` (needed by Notebook 4)

**`lr_cv_folds.csv`**: one row per fold for the tuned model:

| model | fold | accuracy | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|---|
| Logistic regression | 1 | ... | ... | ... | ... | ... |

```python
res = cross_validate(best_model, X_train, y_train, groups=g_train, cv=cv, scoring=scoring)
out = pd.DataFrame({m: res[f"test_{m}"] for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]})
out.insert(0, "fold", range(1, 6)); out.insert(0, "model", "Logistic regression")
out.to_csv(ROOT / "results" / "lr_cv_folds.csv", index=False)
```

**`lr_test_predictions.csv`**: one row per test visit, in the original test order:

```python
pd.DataFrame({"y_true": y_test, "proba": proba_test, "pred": pred_test}) \
  .to_csv(ROOT / "results" / "lr_test_predictions.csv", index=False)
```

The model name must be exactly `Logistic regression`.
