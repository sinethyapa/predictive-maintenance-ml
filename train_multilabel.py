# %%
# importing the libraries
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# %%
BASE_DIR = Path(__file__).resolve().parent
dataset = pd.read_csv(BASE_DIR / "data" / "ai4i2020.csv")

# %%
dataset.head()  # to see the first 5 rows of the dataset

# %%
dataset.info()  # to see the information about the dataset

# %%
plt.figure(figsize=(10, 10))
threshold = 0.80
sns.set_style("whitegrid", {"axes.facecolor": ".0"})
df_cluster2 = dataset.corr(numeric_only=True)
mask = df_cluster2.where((abs(df_cluster2) >= threshold)).isna()
plot_kws = {"s": 1}
sns.heatmap(df_cluster2,
            cmap='RdYlBu',
            annot=True,
            mask=mask,
            linewidths=0.2,
            linecolor='lightgrey').set_facecolor('white')

# %%
dataset.drop(['UDI', 'Product ID'], axis=1, inplace=True)
# Removed the drop for TWF, HDF, PWF, OSF, RNF so we can use them as our multi-label targets
# dataset.drop(['TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1, inplace=True)
"""axis=1 drops the columns and axis=0 drops rows, inplace=True means 
directly add to the data set and do not need to manually assign 
as "datase=dataset.drop()"
for now only check the machine faliure """

# %%
print(dataset["Machine failure"].value_counts(normalize=True) * 100)
# to check wether the data set is balanced or not

# %%
list(dataset)

# %%
# Isolate features (X) by dropping all target variables to prevent data leakage
X = dataset.drop(['Machine failure', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'], axis=1)
# Keep y as 'Machine failure' here so your existing cross-validation code below runs normally
y = dataset['Machine failure']

# %% [markdown]
# Since the dataset is heavily imbalanced, we should address class imbalance using techniques like SMOTE after splitting the data. Feature scaling should be applied after splitting the dataset to avoid data leakage. The scaler must be fitted only on the training data using fit() or fit_transform(), and then applied to both training and test sets using transform().

# %%
# Scaling and encoding categorical data
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from imblearn.pipeline import Pipeline

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
"""
In train_test_split, the stratify parameter ensures that the training and 
testing sets have the same proportion of classes (or labels) as the original 
dataset. This is particularly useful when dealing with imbalanced datasets, 
where some classes are underrepresented.
"""
numeric_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_cols = ["Type"]

numeric_pipeline = Pipeline([
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)
print("Original testing shape:", X_test.shape)
print("Processed testing shape:", X_test_processed.shape)

# %%
"""
Handling imbalanced data via 2 methodes. Random oversampler Randomly duplicates existing failure 
records and SMOTE Creates new synthetic failure records.
"""
from imblearn.over_sampling import RandomOverSampler
from imblearn.over_sampling import SMOTE

rndm_oversampler = RandomOverSampler(sampling_strategy=0.5, random_state=42)
SMOTE_oversampler = SMOTE(sampling_strategy=0.5, random_state=42)

# %%
# define models, final pipeline and cross-validation method
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

models = {
    "Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
    "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
}


# def RndmPipeline(model):
#     return Pipeline([
#         ("preprocessor", preprocessor),
#         ("oversampler", rndm_oversampler),
#         ("model", model),
#     ])

def SMOTEPipeline(model):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("oversampler", SMOTE_oversampler),
        ("model", model),
    ])


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
"""
This creates a 5-fold stratified cross-validation method for evaluating
your RandomOverSampler and SMOTE pipelines.
"""

# %%
# Evaluation metrics
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_auc_score, average_precision_score
)

scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",  # PR-AUC: the most informative metric here
}

# %%
# results

results = []

for name, model in models.items():
    # print(f"Evaluating {name} with Random Oversampling...")
    # rndm_pipeline = RndmPipeline(model)
    # rndm_cv_results = cross_validate(rndm_pipeline, X_train, y_train, cv=cv, scoring=scoring)

    print(f"Evaluating {name} with SMOTE Oversampling...")
    smote_pipeline = SMOTEPipeline(model)
    smote_cv_results = cross_validate(smote_pipeline, X_train, y_train, cv=cv, scoring=scoring)

    results.append({
        "model": name,
        # "rndm_precision": np.mean(rndm_cv_results["test_precision"]),
        # "rndm_recall": np.mean(rndm_cv_results["test_recall"]),
        # "rndm_f1": np.mean(rndm_cv_results["test_f1"]),
        # "rndm_roc_auc": np.mean(rndm_cv_results["test_roc_auc"]),
        # "rndm_pr_auc": np.mean(rndm_cv_results["test_pr_auc"]),
        "smote_precision": np.mean(smote_cv_results["test_precision"]),
        "smote_recall": np.mean(smote_cv_results["test_recall"]),
        "smote_f1": np.mean(smote_cv_results["test_f1"]),
        "smote_roc_auc": np.mean(smote_cv_results["test_roc_auc"]),
        "smote_pr_auc": np.mean(smote_cv_results["test_pr_auc"]),
    })

results_df = pd.DataFrame(results).sort_values(by="smote_pr_auc", ascending=False)
print(results_df.to_string(index=False))
results_df.to_csv(BASE_DIR / "results" / "model_comparison_results.csv", index=False)

# %%
# final model selection and evaluation on test set for Multi-Labels
from sklearn.base import clone
import joblib

final_model_name = "Gradient Boosting"
trained_models = {}
failure_modes = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

print(f"\nTraining multi-label models using {final_model_name}...")

for mode in failure_modes:
    print(f"\n========== Evaluating {mode} ==========")
    y_mode = dataset[mode]

    # Re-split based on the specific target to ensure stratify works correctly for each mode
    X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(
        X, y_mode, test_size=0.2, random_state=42, stratify=y_mode
    )

    # We clone the pipeline so each failure mode gets an independent copy of the preprocessor and model memory
    final_pipeline = clone(SMOTEPipeline(models[final_model_name]))
    final_pipeline.fit(X_train_m, y_train_m)

    y_pred = final_pipeline.predict(X_test_m)
    y_proba = final_pipeline.predict_proba(X_test_m)[:, 1]

    print(classification_report(y_test_m, y_pred, target_names=["No failure", "Failure"]))

    cm = confusion_matrix(y_test_m, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No failure", "Failure"]).plot()
    plt.title(f"{final_model_name} - {mode} Confusion Matrix")
    plt.show()

    print(f"Test ROC-AUC for {mode}:", roc_auc_score(y_test_m, y_proba))
    print(f"Test PR-AUC for {mode}:", average_precision_score(y_test_m, y_proba))

    # Save to the dictionary bundle
    trained_models[mode] = final_pipeline

# %%
# Saving the model dictionary bundle for the HMI
model_filename = BASE_DIR / "models" / "machine_failure_multilabel_models.joblib"
joblib.dump(trained_models, model_filename)
print(f"\nAll multi-label pipelines successfully saved to {model_filename}")