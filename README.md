# PawPredict: Can shelter intake information predict animal adoption?

Final project for Data Mining (FEE308), Fall 2026

| Member | Student number | Work |
|---|---|---|
| Hayrunnisa Gökduman | 23040102066 | Notebook 3: L1 selection, Logistic Regression, Gaussian Naive Bayes, Random Forest, Extra Trees |
| Muammer Bora Dalçık | 23040102037 | Notebooks 1, 2 and 4: EDA, mutual information selection, Decision Tree, k-NN, HistGradientBoosting, AdaBoost, comparison |

Presentation video: (YouTube link will be added)

## Question
Can information known at shelter intake predict whether the visit ends in adoption? This is a binary classification task. The target is 1 for Adoption and Rto-Adopt and 0 for every other known outcome.

## Results
| Model | Columns | CV macro F1 | Test macro F1 | Test ROC-AUC |
|---|---|---|---|---|
| HistGradientBoosting | all 160 | 0.7328 | 0.7370 | 0.8143 |
| Random Forest | all 160 | 0.7313 | 0.7300 | 0.8074 |
| k-NN | 40 (MI) | 0.7214 | 0.7236 | 0.8048 |
| Decision Tree | 40 (MI) | 0.7163 | 0.7177 | 0.7856 |
| Extra Trees | all 160 | 0.7128 | 0.7064 | 0.7814 |
| AdaBoost | all 160 | 0.7116 | 0.7084 | 0.7844 |
| Logistic Regression | 110 (L1) | 0.6735 | 0.6658 | 0.7328 |
| Gaussian Naive Bayes | 110 (L1) | 0.5867 | 0.5713 | 0.6717 |
| Dummy | all 160 | 0.3546 | 0.3546 | 0.5000 |

## Folders
- `data/raw`: the two CSV files
- `src`: `data.py` (loading, matching, features, split), `preprocessing.py` (pipeline steps), `evaluation.py` (folds and metrics)
- `notebooks`: the four notebooks
- `results`: result tables, predictions and data dictionaries
- `report`: report, proposal and figures
- `video`: presentation (.pptx and .mp4)

## How to run
Python 3.13 was used.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux the second line is `source .venv/bin/activate`.

Run the notebooks in this order:

1. `MuammerBoraDalcik_23040102037_PawPredict_FEE308_1.ipynb`: data and EDA
2. `MuammerBoraDalcik_23040102037_PawPredict_FEE308_2.ipynb`: mutual information path (about one hour)
3. `HayrunnisaGokduman_23040102066_PawPredict_FEE308_3.ipynb`: L1 path (can take tens of minutes)
4. `MuammerBoraDalcik_23040102037_PawPredict_FEE308_4.ipynb`: team comparison, reads the results of 2 and 3

The seed is 42 everywhere. All paths are relative.

## Evaluation
The test set (24,589 visits) is separated first and grouped by Animal ID. Five grouped and stratified folds on the training set (98,357 visits) are used for all choices. Metrics: macro F1 (primary), balanced accuracy, ROC-AUC and average precision.

## Data
The data are in `data/raw`. They can also be downloaded from Kaggle: https://www.kaggle.com/datasets/jackdaoud/animal-shelter-analytics

- J. Daoud, "Animal Shelter Analytics," Kaggle, 2021.
- City of Austin, "Austin Animal Center Intakes" and "Austin Animal Center Outcomes," City of Austin Open Data Portal, https://data.austintexas.gov
