"""Titanic survival prediction (Kaggle) with feature engineering and a random forest.

Put Kaggle's train.csv and test.csv next to this file, then run:
    python titanic_random_forest.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
y = train.Survived.to_numpy()
n_train = len(train)

# ---- Features (built without using any survival labels) ----
full = pd.concat([train.drop(columns="Survived"), test], ignore_index=True)

title = full.Name.str.extract(r",\s*([^.]+)\.")[0].str.strip()
title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
title = title.where(title.isin(["Mr", "Miss", "Mrs", "Master"]), "Rare")

# Missing ages: median training age for the same title
age = full.Age.fillna(title.map(full.Age[:n_train].groupby(title[:n_train]).median()))

ticket_size = full.Ticket.map(full.Ticket.value_counts())
fare = (full.Fare / ticket_size).round(2)
fare = fare.fillna(fare[:n_train].median())

features = pd.DataFrame({
    "HasCabin": full.Cabin.notna().astype(int),
    "TicketSize": ticket_size,
    "Title_Class": title + "_" + np.where(full.Pclass < 3, "high", "low"),
    "FareRange": np.searchsorted([8.05, 26.55], fare, side="left") + 1,
    "AgeGroup": np.searchsorted([16, 40.001], age, side="right") + 1,
})
X_all = pd.get_dummies(features, columns=["Title_Class", "FareRange", "AgeGroup"]).astype(float)
X, X_test = X_all[:n_train], X_all[n_train:].reset_index(drop=True)

tickets = full.Ticket.to_numpy()
families = (full.Name.str.split(",").str[0] + "_" + full.Pclass.astype(str)).to_numpy()


def group_survival(known, rows):
    """Survival rate and count of OTHER known passengers sharing a ticket or surname."""
    prior = y[known].mean()
    rate, count = [], []
    for i in rows:
        match = (tickets[known] == tickets[i]) | (families[known] == families[i])
        match &= known != i  # never use a passenger's own result
        count.append(match.sum())
        rate.append(y[known][match].mean() if match.any() else prior)
    return {"GroupSurv": rate, "GroupCount": count}


def forest(n_trees):
    return RandomForestClassifier(n_estimators=n_trees, max_depth=8,
                                  min_samples_leaf=5, random_state=42)


# ---- Cross-validation: group features are rebuilt inside every fold ----
scores = []
for seed in range(3):
    for tr, va in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        model = forest(100).fit(X.iloc[tr].assign(**group_survival(tr, tr)), y[tr])
        pred = model.predict(X.iloc[va].assign(**group_survival(tr, va)))
        scores.append((pred == y[va]).mean())
print(f"CV accuracy: {np.mean(scores):.4f} (std {np.std(scores):.4f})")

# ---- Final model and submission ----
rows = np.arange(n_train)
model = forest(300).fit(X.assign(**group_survival(rows, rows)), y)
test_groups = group_survival(rows, np.arange(n_train, len(full)))
pred = model.predict(X_test.assign(**test_groups))
pd.DataFrame({"PassengerId": test.PassengerId, "Survived": pred}).to_csv("submission.csv", index=False)
print(f"Predicted survivors: {pred.sum()} of {len(pred)}")
