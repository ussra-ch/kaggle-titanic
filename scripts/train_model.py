import pandas as pd

from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
from preprocess import prepare_train_test
import joblib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


train = pd.read_csv("../data/train.csv")
test = pd.read_csv("../data/test.csv")

X, y, X_test, test_ids = prepare_train_test(train, test)

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# models = {
#     "Logistic Regression": LogisticRegression(max_iter=1000),
#     "Random Forest": RandomForestClassifier(
#         n_estimators=200,
#         max_depth=5,
#         random_state=42
#     ),
#     "Gradient Boosting": GradientBoostingClassifier(
#         n_estimators=100,
#         learning_rate=0.05,
#         max_depth=3,
#         random_state=42
#     )
# }

# for name, model in models.items():
#     scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
#     print(name, scores.mean(), scores)
#     # accuracy = accuracy_score(y_val, val_predictions)


model = GradientBoostingClassifier(
    n_estimators=140,
    learning_rate=0.04,
    max_depth=3,
    subsample=0.8,
    random_state=42
)
model.fit(X_train, y_train)
val_predictions = model.predict(X_val)
scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)
accuracy = accuracy_score(y_val, val_predictions)

print("Validation accuracy:", accuracy)
print("Cross-validation scores:", scores)
print("Mean CV accuracy:", scores.mean())

model.fit(X, y)
joblib.dump(model, "./titanic_model.pkl")