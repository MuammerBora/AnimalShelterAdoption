# PawPredict: Can shelter intake information predict animal adoption?

Data Mining (FEE308) final project, team **PawPredict**

| Member | Student number | Responsibility |
|---|---|---|
| Hayrunnisa Gökduman | 23040102066 | Data preparation, logistic regression |
| Muammer Bora Dalçık | 23040102037 | EDA, decision tree, GitHub repository |

**Route:** binary classification. Target: `adopted` = 1 if the visit ended in *Adoption* or *Rto-Adopt*, 0 for any other known outcome.

## Repository structure

```
data/raw/        <- put the Kaggle CSV files here (not included in the repo)
src/data.py      <- loading, intake-outcome matching, feature engineering (shared)
notebooks/       <- numbered Jupyter notebooks of each member
report/          <- proposal and final report (PDF)
video/           <- presentation video (.mp4)
```

## How to reproduce

1. Install Python 3.10+ and the requirements:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. Download the dataset from Kaggle: <https://www.kaggle.com/datasets/jackdaoud/animal-shelter-analytics>
   and copy `Austin_Animal_Center_Intakes.csv` and `Austin_Animal_Center_Outcomes.csv` into `data/raw/`.
3. Check the data pipeline: `python -m src.data`
4. Run the notebooks in `notebooks/` in numerical order.

All random steps use `random_state = 42`.

## Data attribution

[1] J. Daoud, "Animal Shelter Analytics," Kaggle, 2021. [Online]. Available: https://www.kaggle.com/datasets/jackdaoud/animal-shelter-analytics

[2] City of Austin, "Austin Animal Center Intakes" and "Austin Animal Center Outcomes," City of Austin Open Data Portal. [Online]. Available: https://data.austintexas.gov
