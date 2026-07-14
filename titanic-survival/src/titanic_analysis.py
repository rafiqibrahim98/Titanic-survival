"""
Titanic survival analysis & predictive model
=============================================
End-to-end, reproducible pipeline:
  1. Load data
  2. Feature engineering (title, family size, cabin flag, fare-per-person, imputation)
  3. Exploratory survival breakdowns
  4. Cross-validated model comparison
  5. Final model fit + feature importance

Usage:  python titanic_analysis.py Titanic-Dataset.csv
"""
import sys, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # Title from name — a strong proxy for sex + age + social status
    d["Title"] = d["Name"].str.extract(r",\s*([^\.]+)\.")
    title_map = {
        "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
        "Dr": "Officer", "Rev": "Officer", "Col": "Officer",
        "Major": "Officer", "Capt": "Officer",
        "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
        "Don": "Rare", "Dona": "Rare", "Lady": "Rare", "Sir": "Rare",
        "the Countess": "Rare", "Jonkheer": "Rare",
    }
    d["Title"] = d["Title"].map(title_map).fillna("Rare")

    # Family structure
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)

    # Whether a cabin was recorded (proxy for deck / documentation quality)
    d["HasCabin"] = d["Cabin"].notna().astype(int)

    # Imputation
    d["Age"] = d.groupby("Title")["Age"].transform(lambda s: s.fillna(s.median()))
    d["Age"] = d["Age"].fillna(d["Age"].median())
    d["Fare"] = d["Fare"].fillna(d["Fare"].median())
    d["Embarked"] = d["Embarked"].fillna("S")

    # Fare per person (tickets are often shared across a group)
    d["FarePerPerson"] = d["Fare"] / d.groupby("Ticket")["Ticket"].transform("count")

    # Encode
    d["Sex"] = (d["Sex"] == "female").astype(int)
    d = pd.get_dummies(d, columns=["Embarked", "Title"], drop_first=True)
    return d


def main(path: str):
    df = pd.read_csv(path)
    print(f"Loaded {df.shape[0]} passengers, {df.shape[1]} columns")
    print(f"Overall survival rate: {df['Survived'].mean():.1%}\n")

    # --- Quick exploratory breakdowns ------------------------------------
    print("Survival by sex:")
    print(df.groupby("Sex")["Survived"].mean().round(3), "\n")
    print("Survival by class:")
    print(df.groupby("Pclass")["Survived"].mean().round(3), "\n")

    # --- Model ------------------------------------------------------------
    d = engineer(df)
    drop_cols = ["PassengerId", "Survived", "Name", "Ticket", "Cabin"]
    X = d.drop(columns=drop_cols)
    y = d["Survived"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "LogisticRegression": Pipeline([("sc", StandardScaler()),
                                        ("m", LogisticRegression(max_iter=1000))]),
        "RandomForest": RandomForestClassifier(
            n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
    }

    print("5-fold cross-validated accuracy:")
    best_name, best_score, best_model = None, 0.0, None
    for name, m in models.items():
        s = cross_val_score(m, X, y, cv=cv, scoring="accuracy")
        print(f"  {name:20s} {s.mean():.4f} +/- {s.std():.4f}")
        if s.mean() > best_score:
            best_name, best_score, best_model = name, s.mean(), m
    print(f"\nBest model: {best_name} ({best_score:.1%})\n")

    # Feature importance via a fitted forest (interpretable)
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=42).fit(X, y)
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("Feature importance (top drivers of survival):")
    print(imp.round(4).head(10).to_string())

    return best_model.fit(X, y), X.columns


if __name__ == "__main__":
    csv = sys.argv[1] if len(sys.argv) > 1 else "Titanic-Dataset.csv"
    main(csv)
