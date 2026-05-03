import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, fbeta_score, roc_auc_score, confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "BankChurners.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

DROP_COLS = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2",
]
TARGET_COL = "Attrition_Flag"
TARGET_MAP = {"Existing Customer": 0, "Attrited Customer": 1}
BEST_PARAMS = {
    "iterations": 435,
    "learning_rate": 0.08545901744057517,
    "depth": 5,
    "l2_leaf_reg": 3.3903849118545817,
}
BEST_THRESHOLD = 0.37


def load_clean_data():
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df[TARGET_COL] = df[TARGET_COL].map(TARGET_MAP)
    return df


def evaluate(name, y_true, y_pred, y_prob):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1-Score": f1_score(y_true, y_pred),
        "F2-Score": fbeta_score(y_true, y_pred, beta=2),
        "ROC-AUC": roc_auc_score(y_true, y_prob),
        "Confusion Matrix": confusion_matrix(y_true, y_pred).tolist(),
        "Classification Report": classification_report(y_true, y_pred, output_dict=True),
    }


def main():
    df = load_clean_data()
    cat_features = df.select_dtypes(include=["object"]).columns.tolist()
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
    )

    baseline = CatBoostClassifier(auto_class_weights="Balanced", random_seed=42, verbose=0, thread_count=2)
    baseline.fit(
        X_tr,
        y_tr,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        use_best_model=True,
    )
    y_prob_base = baseline.predict_proba(X_test)[:, 1]
    y_pred_base = baseline.predict(X_test)

    model = CatBoostClassifier(
        auto_class_weights="Balanced", verbose=0, thread_count=2, random_seed=42, **BEST_PARAMS
    )
    model.fit(
        X_tr,
        y_tr,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        use_best_model=True,
    )
    y_prob_bo = model.predict_proba(X_test)[:, 1]
    y_pred_bo = (y_prob_bo >= BEST_THRESHOLD).astype(int)

    model.save_model(str(MODEL_DIR / "catboost_bo_model.cbm"))
    baseline.save_model(str(MODEL_DIR / "catboost_baseline_model.cbm"))

    metrics = [
        evaluate("CatBoost", y_test, y_pred_base, y_prob_base),
        evaluate("CatBoost + Bayesian Optimization", y_test, y_pred_bo, y_prob_bo),
    ]

    metadata = {
        "target_col": TARGET_COL,
        "target_mapping": TARGET_MAP,
        "drop_cols": DROP_COLS,
        "feature_cols": X.columns.tolist(),
        "categorical_cols": cat_features,
        "numerical_cols": X.select_dtypes(include=["int64", "float64"]).columns.tolist(),
        "best_params": BEST_PARAMS,
        "best_threshold": BEST_THRESHOLD,
        "metrics": metrics,
    }

    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    X_test.to_csv(MODEL_DIR / "X_test.csv", index=False)
    y_test.to_csv(MODEL_DIR / "y_test.csv", index=False)
    print("Model dan metadata berhasil disimpan di folder model/")


if __name__ == "__main__":
    main()
