import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(project_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path


def load_data(
    train_path: Path,
    val_path: Path,
    test_path: Path,
    target_col: str,
):
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    for file_name, df in {
        "train.csv": train_df,
        "val.csv": val_df,
        "test.csv": test_df,
    }.items():
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' must be present in {file_name}.")

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]

    X_val = val_df.drop(columns=[target_col])
    y_val = val_df[target_col]

    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    return X_train, y_train, X_val, y_val, X_test, y_test


def find_best_threshold(y_true, y_proba, metric: str = "balanced_accuracy"):
    thresholds = np.arange(0.10, 0.91, 0.05)

    best_threshold = 0.50
    best_score = -1.0
    threshold_results = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        bal_acc = balanced_accuracy_score(y_true, y_pred)

        row = {
            "threshold": round(float(threshold), 2),
            "precision_1": float(precision),
            "recall_1": float(recall),
            "f1_1": float(f1),
            "balanced_accuracy": float(bal_acc),
        }
        threshold_results.append(row)

        if metric == "f1":
            score = f1
        elif metric == "recall":
            score = recall
        elif metric == "balanced_accuracy":
            score = bal_acc
        else:
            raise ValueError("metric must be 'f1', 'recall', or 'balanced_accuracy'.")

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, best_score, threshold_results


def calculate_metrics(y_true, y_pred, y_proba=None) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }

    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))

    return metrics


def print_results(model_name: str, metrics: dict, y_true, y_pred) -> None:
    print("\n" + "=" * 100)
    print(f"MODEL: {model_name}")
    print("=" * 100)

    print("Metrics:")
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))

    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))


def save_confusion_matrix_image(
    y_true,
    y_pred,
    model_name: str,
    save_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_results(
    output_dir: Path,
    model_name: str,
    metrics: dict,
    y_true,
    y_pred,
    best_params: dict,
    selected_threshold: float | None = None,
    threshold_selection_metric: str | None = None,
    threshold_results: list[dict] | None = None,
) -> None:
    model_dir = output_dir / model_name.lower().replace(" ", "_")
    ensure_dir(model_dir)

    with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    report = classification_report(
        y_true,
        y_pred,
        digits=4,
        zero_division=0,
        output_dict=True,
    )
    with open(model_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    cm = confusion_matrix(y_true, y_pred).tolist()
    with open(model_dir / "confusion_matrix.json", "w", encoding="utf-8") as f:
        json.dump({"confusion_matrix": cm}, f, indent=4, ensure_ascii=False)

    save_confusion_matrix_image(
        y_true=y_true,
        y_pred=y_pred,
        model_name=model_name,
        save_path=model_dir / "confusion_matrix.png",
    )

    serializable_params = {}
    for key, value in best_params.items():
        if isinstance(value, (np.integer, np.floating)):
            serializable_params[key] = value.item()
        else:
            serializable_params[key] = value

    with open(model_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(serializable_params, f, indent=4, ensure_ascii=False)

    if selected_threshold is not None:
        with open(model_dir / "selected_threshold.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "selected_threshold": float(selected_threshold),
                    "threshold_selection_metric": threshold_selection_metric,
                },
                f,
                indent=4,
                ensure_ascii=False,
            )

    if threshold_results is not None:
        with open(model_dir / "threshold_search.json", "w", encoding="utf-8") as f:
            json.dump(threshold_results, f, indent=4, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train stroke prediction models")
    parser.add_argument("--data_dir", type=str, default="data/prepared")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="artifacts/results")
    parser.add_argument("--target_col", type=str, default="stroke")
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--cv_folds", type=int, default=3)
    parser.add_argument(
        "--threshold_metric",
        type=str,
        default="balanced_accuracy",
        choices=["balanced_accuracy", "f1", "recall"],
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    data_dir = resolve_path(project_root, args.data_dir)
    models_dir = resolve_path(project_root, args.models_dir)
    results_dir = resolve_path(project_root, args.results_dir)

    ensure_dir(models_dir)
    ensure_dir(results_dir)

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"
    preprocessor_path = data_dir / "preprocessor.joblib"

    for required_path in [train_path, val_path, test_path, preprocessor_path]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required file not found: {required_path}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        target_col=args.target_col,
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"X_val shape:   {X_val.shape}")
    print(f"X_test shape:  {X_test.shape}")

    print("\nClass distribution:")
    print("Train:")
    print(y_train.value_counts().sort_index())
    print("Validation:")
    print(y_val.value_counts().sort_index())
    print("Test:")
    print(y_test.value_counts().sort_index())

    preprocessor = joblib.load(preprocessor_path)

    X_train_prepared = preprocessor.transform(X_train)
    X_val_prepared = preprocessor.transform(X_val)
    X_test_prepared = preprocessor.transform(X_test)

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0

    print(f"\nPrepared train shape: {X_train_prepared.shape}")
    print(f"Prepared val shape:   {X_val_prepared.shape}")
    print(f"Prepared test shape:  {X_test_prepared.shape}")
    print(f"\nscale_pos_weight for XGBoost: {scale_pos_weight:.4f}")

    cv = StratifiedKFold(
        n_splits=args.cv_folds,
        shuffle=True,
        random_state=args.random_state,
    )

    models_config = {
        "Logistic Regression": {
            "model": LogisticRegression(
                max_iter=5000,
                random_state=args.random_state,
            ),
            "params": {
                "C": [0.01, 0.1, 1.0],
                "solver": ["liblinear", "lbfgs"],
                "class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "model": RandomForestClassifier(
                random_state=args.random_state,
                n_jobs=-1,
            ),
            "params": {
                "n_estimators": [200, 300],
                "max_depth": [5, 10],
                "min_samples_split": [5, 10],
                "min_samples_leaf": [2, 4],
                "class_weight": [None, "balanced"],
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                random_state=args.random_state,
                eval_metric="logloss",
                n_jobs=-1,
                scale_pos_weight=scale_pos_weight,
            ),
            "params": {
                "n_estimators": [200, 300],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
                "min_child_weight": [1, 3],
                "reg_alpha": [0.0],
                "reg_lambda": [1.0, 2.0],
            },
        },
    }

    all_results = {}

    for model_name, config in models_config.items():
        print("\n" + "#" * 100)
        print(f"Training {model_name}")
        print("#" * 100)

        grid_search = GridSearchCV(
            estimator=clone(config["model"]),
            param_grid=config["params"],
            scoring="balanced_accuracy",
            cv=cv,
            n_jobs=-1,
            verbose=1,
        )

        grid_search.fit(X_train_prepared, y_train)

        best_classifier = grid_search.best_estimator_
        raw_best_params = grid_search.best_params_

        best_params = {f"classifier__{k}": v for k, v in raw_best_params.items()}

        print(f"Best CV balanced_accuracy: {grid_search.best_score_:.4f}")
        print("Best params:")
        for k, v in best_params.items():
            print(f"  {k}: {v}")

        val_proba = best_classifier.predict_proba(X_val_prepared)[:, 1]
        best_threshold, best_threshold_score, threshold_results = find_best_threshold(
            y_true=y_val,
            y_proba=val_proba,
            metric=args.threshold_metric,
        )

        print(f"Best threshold on validation: {best_threshold:.2f}")
        print(f"Best validation {args.threshold_metric}: {best_threshold_score:.4f}")

        y_proba = best_classifier.predict_proba(X_test_prepared)[:, 1]
        y_pred = (y_proba >= best_threshold).astype(int)

        metrics = calculate_metrics(y_test, y_pred, y_proba)
        print_results(model_name, metrics, y_test, y_pred)

        final_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", best_classifier),
            ]
        )

        model_filename = model_name.lower().replace(" ", "_") + ".joblib"
        joblib.dump(final_pipeline, models_dir / model_filename)

        save_results(
            output_dir=results_dir,
            model_name=model_name,
            metrics=metrics,
            y_true=y_test,
            y_pred=y_pred,
            best_params=best_params,
            selected_threshold=best_threshold,
            threshold_selection_metric=args.threshold_metric,
            threshold_results=threshold_results,
        )

        all_results[model_name] = {
            "best_cv_metric": "balanced_accuracy",
            "best_cv_score": float(grid_search.best_score_),
            "best_params": {
                k: (v.item() if isinstance(v, (np.integer, np.floating)) else v)
                for k, v in best_params.items()
            },
            "selected_threshold": float(best_threshold),
            "threshold_selection_metric": args.threshold_metric,
            "best_validation_threshold_score": float(best_threshold_score),
            "test_metrics": metrics,
        }

    with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)

    print("\nTraining completed.")
    print(f"Models saved to: {models_dir}")
    print(f"Results saved to: {results_dir}")


if __name__ == "__main__":
    main()













# import argparse
# import json
# from pathlib import Path
#
# import joblib
# import numpy as np
# import pandas as pd
# from sklearn.base import clone
# from sklearn.compose import ColumnTransformer
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.impute import SimpleImputer
# from sklearn.linear_model import LogisticRegression
# from sklearn.metrics import (
#     accuracy_score,
#     balanced_accuracy_score,
#     classification_report,
#     confusion_matrix,
#     f1_score,
#     precision_score,
#     recall_score,
#     roc_auc_score,
# )
# from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
# from sklearn.pipeline import Pipeline
# from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
# from xgboost import XGBClassifier
#
#
# def ensure_dir(path: Path) -> None:
#     path.mkdir(parents=True, exist_ok=True)
#
#
# def load_data(train_path: Path, test_path: Path, target_col: str):
#     train_df = pd.read_csv(train_path)
#     test_df = pd.read_csv(test_path)
#
#     if target_col not in train_df.columns or target_col not in test_df.columns:
#         raise ValueError(f"Target column '{target_col}' must be present in both files.")
#
#     X_train = train_df.drop(columns=[target_col])
#     y_train = train_df[target_col]
#
#     X_test = test_df.drop(columns=[target_col])
#     y_test = test_df[target_col]
#
#     return X_train, X_test, y_train, y_test
#
#
# def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
#     numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
#     categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
#
#     numeric_pipeline = Pipeline(
#         steps=[
#             ("imputer", SimpleImputer(strategy="median")),
#             ("scaler", MinMaxScaler()),
#         ]
#     )
#
#     categorical_pipeline = Pipeline(
#         steps=[
#             ("imputer", SimpleImputer(strategy="most_frequent")),
#             ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
#         ]
#     )
#
#     preprocessor = ColumnTransformer(
#         transformers=[
#             ("num", numeric_pipeline, numeric_features),
#             ("cat", categorical_pipeline, categorical_features),
#         ]
#     )
#
#     return preprocessor
#
#
# def find_best_threshold(y_true, y_proba, metric: str = "balanced_accuracy"):
#     thresholds = np.arange(0.10, 0.91, 0.05)
#
#     best_threshold = 0.50
#     best_score = -1.0
#     threshold_results = []
#
#     for threshold in thresholds:
#         y_pred = (y_proba >= threshold).astype(int)
#
#         precision = precision_score(y_true, y_pred, zero_division=0)
#         recall = recall_score(y_true, y_pred, zero_division=0)
#         f1 = f1_score(y_true, y_pred, zero_division=0)
#         bal_acc = balanced_accuracy_score(y_true, y_pred)
#
#         row = {
#             "threshold": round(float(threshold), 2),
#             "precision_1": float(precision),
#             "recall_1": float(recall),
#             "f1_1": float(f1),
#             "balanced_accuracy": float(bal_acc),
#         }
#         threshold_results.append(row)
#
#         if metric == "f1":
#             score = f1
#         elif metric == "recall":
#             score = recall
#         elif metric == "balanced_accuracy":
#             score = bal_acc
#         else:
#             raise ValueError("metric must be 'f1', 'recall', or 'balanced_accuracy'.")
#
#         if score > best_score:
#             best_score = score
#             best_threshold = float(threshold)
#
#     return best_threshold, best_score, threshold_results
#
#
# def calculate_metrics(y_true, y_pred, y_proba=None) -> dict:
#     metrics = {
#         "accuracy": float(accuracy_score(y_true, y_pred)),
#         "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
#         "precision_1": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
#         "recall_1": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
#         "f1_1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
#     }
#
#     if y_proba is not None:
#         metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
#
#     return metrics
#
#
# def print_results(model_name: str, metrics: dict, y_true, y_pred) -> None:
#     print("\n" + "=" * 80)
#     print(f"MODEL: {model_name}")
#     print("=" * 80)
#
#     print("Metrics:")
#     for key, value in metrics.items():
#         print(f"{key:20s}: {value:.4f}")
#
#     print("\nClassification report:")
#     print(classification_report(y_true, y_pred, digits=4, zero_division=0))
#
#     print("Confusion matrix:")
#     print(confusion_matrix(y_true, y_pred))
#
#
# def save_results(
#     output_dir: Path,
#     model_name: str,
#     metrics: dict,
#     y_true,
#     y_pred,
#     best_params: dict,
#     selected_threshold: float | None = None,
#     threshold_selection_metric: str | None = None,
#     threshold_results: list[dict] | None = None,
# ) -> None:
#     model_dir = output_dir / model_name.lower().replace(" ", "_")
#     ensure_dir(model_dir)
#
#     with open(model_dir / "metrics.json", "w", encoding="utf-8") as f:
#         json.dump(metrics, f, indent=4, ensure_ascii=False)
#
#     report = classification_report(
#         y_true, y_pred, digits=4, zero_division=0, output_dict=True
#     )
#     with open(model_dir / "classification_report.json", "w", encoding="utf-8") as f:
#         json.dump(report, f, indent=4, ensure_ascii=False)
#
#     cm = confusion_matrix(y_true, y_pred).tolist()
#     with open(model_dir / "confusion_matrix.json", "w", encoding="utf-8") as f:
#         json.dump({"confusion_matrix": cm}, f, indent=4, ensure_ascii=False)
#
#     serializable_params = {}
#     for key, value in best_params.items():
#         if isinstance(value, (np.integer, np.floating)):
#             serializable_params[key] = value.item()
#         else:
#             serializable_params[key] = value
#
#     with open(model_dir / "best_params.json", "w", encoding="utf-8") as f:
#         json.dump(serializable_params, f, indent=4, ensure_ascii=False)
#
#     if selected_threshold is not None:
#         with open(model_dir / "selected_threshold.json", "w", encoding="utf-8") as f:
#             json.dump(
#                 {
#                     "selected_threshold": float(selected_threshold),
#                     "threshold_selection_metric": threshold_selection_metric,
#                 },
#                 f,
#                 indent=4,
#                 ensure_ascii=False,
#             )
#
#     if threshold_results is not None:
#         with open(model_dir / "threshold_search.json", "w", encoding="utf-8") as f:
#             json.dump(threshold_results, f, indent=4, ensure_ascii=False)
#
#
# def main() -> None:
#     parser = argparse.ArgumentParser(description="Train stroke prediction models")
#     parser.add_argument("--data_dir", type=str, default="data/prepared")
#     parser.add_argument("--models_dir", type=str, default="models")
#     parser.add_argument("--results_dir", type=str, default="artifacts/results")
#     parser.add_argument("--target_col", type=str, default="stroke")
#     parser.add_argument("--random_state", type=int, default=42)
#     parser.add_argument("--cv_folds", type=int, default=3)
#     parser.add_argument("--validation_size", type=float, default=0.2)
#     parser.add_argument(
#         "--threshold_metric",
#         type=str,
#         default="balanced_accuracy",
#         choices=["balanced_accuracy", "f1", "recall"],
#     )
#     args = parser.parse_args()
#
#     script_dir = Path(__file__).resolve().parent
#     project_root = script_dir.parent
#
#     data_dir = Path(args.data_dir)
#     if not data_dir.is_absolute():
#         data_dir = (project_root / data_dir).resolve()
#
#     models_dir = Path(args.models_dir)
#     if not models_dir.is_absolute():
#         models_dir = (project_root / models_dir).resolve()
#
#     results_dir = Path(args.results_dir)
#     if not results_dir.is_absolute():
#         results_dir = (project_root / results_dir).resolve()
#
#     ensure_dir(models_dir)
#     ensure_dir(results_dir)
#
#     train_path = data_dir / "train.csv"
#     test_path = data_dir / "test.csv"
#
#     if not train_path.exists():
#         raise FileNotFoundError(f"Train file not found: {train_path}")
#     if not test_path.exists():
#         raise FileNotFoundError(f"Test file not found: {test_path}")
#
#     X_train, X_test, y_train, y_test = load_data(train_path, test_path, args.target_col)
#
#     X_fit, X_val, y_fit, y_val = train_test_split(
#         X_train,
#         y_train,
#         test_size=args.validation_size,
#         random_state=args.random_state,
#         stratify=y_train,
#     )
#
#     print(f"X_fit shape: {X_fit.shape}")
#     print(f"X_val shape: {X_val.shape}")
#     print(f"X_test shape: {X_test.shape}")
#
#     print("\nClass distribution:")
#     print("Fit:")
#     print(y_fit.value_counts().sort_index())
#     print("Validation:")
#     print(y_val.value_counts().sort_index())
#     print("Test:")
#     print(y_test.value_counts().sort_index())
#
#     preprocessor = build_preprocessor(X_fit)
#
#     cv = StratifiedKFold(
#         n_splits=args.cv_folds,
#         shuffle=True,
#         random_state=args.random_state,
#     )
#
#     neg_count = int((y_fit == 0).sum())
#     pos_count = int((y_fit == 1).sum())
#     scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1.0
#
#     print(f"\nscale_pos_weight for XGBoost: {scale_pos_weight:.4f}")
#
#     models_config = {
#         "Logistic Regression": {
#             "model": LogisticRegression(
#                 max_iter=5000,
#                 random_state=args.random_state,
#             ),
#             "params": {
#                 "classifier__C": [0.01, 0.1, 1.0],
#                 "classifier__solver": ["liblinear", "lbfgs"],
#                 "classifier__class_weight": [None, "balanced"],
#             },
#         },
#         "Random Forest": {
#             "model": RandomForestClassifier(
#                 random_state=args.random_state,
#                 n_jobs=-1,
#             ),
#             "params": {
#                 "classifier__n_estimators": [200, 300],
#                 "classifier__max_depth": [5, 10],
#                 "classifier__min_samples_split": [5, 10],
#                 "classifier__min_samples_leaf": [2, 4],
#                 "classifier__class_weight": [None, "balanced"],
#             },
#         },
#         "XGBoost": {
#             "model": XGBClassifier(
#                 random_state=args.random_state,
#                 eval_metric="logloss",
#                 n_jobs=-1,
#                 scale_pos_weight=scale_pos_weight,
#             ),
#             "params": {
#                 "classifier__n_estimators": [200, 300],
#                 "classifier__max_depth": [3, 5],
#                 "classifier__learning_rate": [0.05, 0.1],
#                 "classifier__subsample": [0.8],
#                 "classifier__colsample_bytree": [0.8],
#                 "classifier__min_child_weight": [1, 3],
#                 "classifier__reg_alpha": [0.0],
#                 "classifier__reg_lambda": [1.0, 2.0],
#             },
#         },
#     }
#
#     all_results = {}
#
#     for model_name, config in models_config.items():
#         print("\n" + "#" * 80)
#         print(f"Training {model_name}")
#         print("#" * 80)
#
#         pipeline = Pipeline(
#             steps=[
#                 ("preprocessor", preprocessor),
#                 ("classifier", clone(config["model"])),
#             ]
#         )
#
#         grid_search = GridSearchCV(
#             estimator=pipeline,
#             param_grid=config["params"],
#             scoring="balanced_accuracy",
#             cv=cv,
#             n_jobs=-1,
#             verbose=1,
#         )
#
#         grid_search.fit(X_fit, y_fit)
#
#         best_model = grid_search.best_estimator_
#         best_params = grid_search.best_params_
#
#         print(f"Best CV balanced_accuracy: {grid_search.best_score_:.4f}")
#         print("Best params:")
#         for k, v in best_params.items():
#             print(f"  {k}: {v}")
#
#         val_proba = best_model.predict_proba(X_val)[:, 1]
#         best_threshold, best_threshold_score, threshold_results = find_best_threshold(
#             y_true=y_val,
#             y_proba=val_proba,
#             metric=args.threshold_metric,
#         )
#
#         print(f"Best threshold on validation: {best_threshold:.2f}")
#         print(f"Best validation {args.threshold_metric}: {best_threshold_score:.4f}")
#
#         y_proba = best_model.predict_proba(X_test)[:, 1]
#         y_pred = (y_proba >= best_threshold).astype(int)
#
#         metrics = calculate_metrics(y_test, y_pred, y_proba)
#         print_results(model_name, metrics, y_test, y_pred)
#
#         model_filename = model_name.lower().replace(" ", "_") + ".joblib"
#         joblib.dump(best_model, models_dir / model_filename)
#
#         save_results(
#             output_dir=results_dir,
#             model_name=model_name,
#             metrics=metrics,
#             y_true=y_test,
#             y_pred=y_pred,
#             best_params=best_params,
#             selected_threshold=best_threshold,
#             threshold_selection_metric=args.threshold_metric,
#             threshold_results=threshold_results,
#         )
#
#         all_results[model_name] = {
#             "best_cv_metric": "balanced_accuracy",
#             "best_cv_score": float(grid_search.best_score_),
#             "best_params": {
#                 k: (v.item() if isinstance(v, (np.integer, np.floating)) else v)
#                 for k, v in best_params.items()
#             },
#             "selected_threshold": float(best_threshold),
#             "threshold_selection_metric": args.threshold_metric,
#             "best_validation_threshold_score": float(best_threshold_score),
#             "test_metrics": metrics,
#         }
#
#     with open(results_dir / "summary.json", "w", encoding="utf-8") as f:
#         json.dump(all_results, f, indent=4, ensure_ascii=False)
#
#     print("\nTraining completed.")
#     print(f"Models saved to: {models_dir}")
#     print(f"Results saved to: {results_dir}")
#
#
# if __name__ == "__main__":
#     main()
