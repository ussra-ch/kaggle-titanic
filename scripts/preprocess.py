import numpy as np
import pandas as pd 


data = pd.read_csv("../data/train.csv")

def create_features(df):
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    # df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["TicketGroupSize"] = df.groupby("Ticket")["Ticket"].transform("count")
    # df["IsAlone"] =  df[["FamilySize", "TicketGroupSize"]].max(axis=1)
    # df["IsAlone"] =  df.groupby("Ticket")["Ticket"].transform("count")
    return df

def fill_missing_values(df):
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    return df

def encode_features(df):
    df["Sex"] = df["Sex"].map({
        "male": 0,
        "female": 1
    })
    df["IsMother"] = (
        (df["Sex"] == 1) &
        (df["Parch"] > 0) &
        (df["Age"] > 18)
    ).astype(int)
    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

    return df

def drop_unused_columns(df):
    columns_to_drop = ["Name", "Ticket", "Cabin", "TicketGroupSize"]
    df = df.drop(columns=columns_to_drop)
    return df


def preprocess_data(df):
    df = create_features(df)
    df = fill_missing_values(df)
    df = encode_features(df)
    df = drop_unused_columns(df)

    return df

def prepare_train_test(train_df, test_df):
    train_clean = preprocess_data(train_df)
    test_clean = preprocess_data(test_df)

    y = train_clean["Survived"]
    X = train_clean.drop(columns=["Survived", "PassengerId"])

    test_ids = test_clean["PassengerId"]
    X_test = test_clean.drop(columns=["PassengerId"])

    X, X_test = X.align(X_test, join="left", axis=1, fill_value=0)

    return X, y, X_test, test_ids