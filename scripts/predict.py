import pandas as pd
import joblib

from preprocess import prepare_train_test


train = pd.read_csv("../data/train.csv")
test = pd.read_csv("../data/test.csv")

_, _, X_test, test_ids = prepare_train_test(train, test)

model = joblib.load("./titanic_model.pkl")

survival_probabilities = model.predict_proba(X_test)[:, 1]
predictions = (survival_probabilities >= 0.52).astype(int)

submission = pd.DataFrame({
    "PassengerId": test_ids,
    "Survived": predictions
})

submission.to_csv("../submission.csv", index=False)

print("submission.csv created successfully.")