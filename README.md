# Titanic Survival Prediction

This project solves the Kaggle Titanic machine learning competition. The goal is to predict whether each passenger survived the Titanic disaster using the passenger information provided in the dataset.

The final submission reached a Kaggle accuracy of **0.79**, which passes the required project threshold of **0.789**.

## Problem Type

This is a binary classification problem. The model predicts one of two possible values:

- `0`: the passenger did not survive
- `1`: the passenger survived

## Dataset

The project uses the standard Kaggle Titanic files:

- `train.csv`: training data, including the target column `Survived`
- `test.csv`: passenger data used to generate final predictions
- `gender_submission.csv`: Kaggle's example submission format

The main input columns include passenger class, sex, age, family information, ticket fare, ticket number, cabin, and embarkation port.

## Exploratory Data Analysis

The EDA notebook was used to understand the relationship between passenger characteristics and survival. The analysis focused on questions such as:

- Did women survive more than men?
- Did first-class passengers survive more than third-class passengers?
- Did children have a better survival rate?
- Did fare, embarkation port, or family size affect survival?
- Are missing values important before modeling?
- Can ticket groups or family-based features improve prediction?

The strongest signals found during exploration were `Sex`, `Pclass`, family-related features, and ticket group size.

## Preprocessing

The preprocessing pipeline prepares both training and test data in the same way. It includes:

- Filling missing values in `Age`, `Fare`, and `Embarked`
- Encoding categorical columns such as `Sex` and `Embarked`
- Creating engineered features:
  - `FamilySize`
  - `IsAlone`
  - `IsMother`
- Dropping raw columns that are not used directly by the final model:
  - `Name`
  - `Ticket`
  - `Cabin`

Several additional features were tested, including `Title`, `Is_Married`, `SexPclass`, and child-family interaction features. These did not improve the Kaggle score, so they were not kept in the final version.

## Model

The final model is a `GradientBoostingClassifier`.

Gradient Boosting was chosen because it performs well on small tabular datasets and can learn non-linear relationships between features. Several models and parameter settings were tested, and the final version was selected based on validation performance and Kaggle submission results.

## Result

Final Kaggle accuracy:

```text
0.79
```

Required accuracy:

```text
0.789
```

The final model successfully passed the required accuracy threshold.

Kaggle username: ychatoua_01EDU_oujda_08_2026

## Project Structure

```text
kaggle-titanic/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── notebook/
│   └── main.ipynb
├── scripts/
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
├── submission.csv
├── requirements.txt
└── README.md
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:
```bash
cd scripts
python train_model.py
python predict.py
```
The generated `submission.csv` file can then be uploaded to Kaggle.


