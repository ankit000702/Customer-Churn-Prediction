
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Load dataset
df = pd.read_csv("data/cleaned_churn.csv")

X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# Identify feature types
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define pipelines
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])

forest_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

# Hyperparameter search spaces
searches = {
    "Logistic Regression": (
        logistic_pipeline,
        {
            "model__C": [0.01, 0.1, 1, 5, 10, 20],
            "model__class_weight": [None, "balanced"]
        }
    ),
    "Random Forest": (
        forest_pipeline,
        {
            "model__n_estimators": [100, 200, 300, 500],
            "model__max_depth": [None, 5, 10, 15, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced"]
        }
    )
}

best_score = 0
best_model = None
best_name = ""

# Tune both models
for name, (pipeline, params) in searches.items():

    print("\nTuning:", name)

    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=params,
        n_iter=12,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    search.fit(X_train, y_train)

    tuned_model = search.best_estimator_

    predictions = tuned_model.predict(X_test)
    probabilities = tuned_model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("\nBest parameters:", search.best_params_)
    print("Cross-validation ROC-AUC:", search.best_score_)
    print("Test Accuracy:", accuracy)
    print("Test ROC-AUC:", auc)

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    if auc > best_score:
        best_score = auc
        best_model = tuned_model
        best_name = name

# Save optimized model
joblib.dump(best_model, "best_churn_model.pkl")

print("\n================================")
print("BEST OPTIMIZED MODEL:", best_name)
print("BEST TEST ROC-AUC:", best_score)
print("Model saved successfully!")
print("================================")
