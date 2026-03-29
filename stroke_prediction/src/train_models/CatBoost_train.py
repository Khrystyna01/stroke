import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(project_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path


def load_data(train_path: Path, val_path: Path, test_path: Path, target_col: str):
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


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor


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


def save_confusion_matrix_image(y_true, y_pred, model_name: str, save_path: Path) -> None:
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
    threshold_results: list[dict] | None = None,
    best_validation_metrics: dict | None = None,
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
            json.dump({"selected_threshold": float(selected_threshold)}, f, indent=4, ensure_ascii=False)

    if threshold_results is not None:
        with open(model_dir / "threshold_search.json", "w", encoding="utf-8") as f:
            json.dump(threshold_results, f, indent=4, ensure_ascii=False)

    if best_validation_metrics is not None:
        with open(model_dir / "best_validation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(best_validation_metrics, f, indent=4, ensure_ascii=False)


def search_best_threshold(y_true, y_proba, min_recall: float = 0.78):
    thresholds = np.arange(0.20, 0.81, 0.02)
    results = []

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)

        results.append(
            {
                "threshold": float(round(threshold, 2)),
                "accuracy": float(acc),
                "precision_1": float(precision),
                "recall_1": float(recall),
                "f1_1": float(f1),
                "balanced_accuracy": float(bal_acc),
            }
        )

    acceptable = [r for r in results if r["recall_1"] >= min_recall]

    if acceptable:
        best = max(
            acceptable,
            key=lambda x: (x["accuracy"], x["f1_1"], x["balanced_accuracy"]),
        )
    else:
        best = max(
            results,
            key=lambda x: (x["recall_1"], x["f1_1"], x["accuracy"]),
        )

    return best, results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CatBoost model for stroke prediction")
    parser.add_argument("--data_dir", type=str, default="data/prepared")
    parser.add_argument("--models_dir", type=str, default="models")
    parser.add_argument("--results_dir", type=str, default="artifacts/results")
    parser.add_argument("--target_col", type=str, default="stroke")
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--min_recall", type=float, default=0.78)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent

    data_dir = resolve_path(project_root, args.data_dir)
    models_dir = resolve_path(project_root, args.models_dir)
    results_dir = resolve_path(project_root, args.results_dir)

    ensure_dir(models_dir)
    ensure_dir(results_dir)

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"

    for required_path in [train_path, val_path, test_path]:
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

    preprocessor = build_preprocessor(X_train)
    X_train_prepared = preprocessor.fit_transform(X_train)
    X_val_prepared = preprocessor.transform(X_val)
    X_test_prepared = preprocessor.transform(X_test)

    print(f"\nPrepared train shape: {X_train_prepared.shape}")
    print(f"Prepared val shape:   {X_val_prepared.shape}")
    print(f"Prepared test shape:  {X_test_prepared.shape}")

    param_grid = {
        "depth": [4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.07],
        "iterations": [300, 500, 700],
        "l2_leaf_reg": [3, 5, 7],
        "random_strength": [0.5, 1.0, 2.0],
        "class_weight_pos": [2.0, 2.5, 3.0, 3.5, 4.0],
    }

    combinations = list(
        product(
            param_grid["depth"],
            param_grid["learning_rate"],
            param_grid["iterations"],
            param_grid["l2_leaf_reg"],
            param_grid["random_strength"],
            param_grid["class_weight_pos"],
        )
    )

    combinations = combinations[:120]

    print(f"\nNumber of tested CatBoost configs: {len(combinations)}")

    best_model = None
    best_params = None
    best_threshold = None
    best_val_metrics = None
    best_search_score = -1.0
    all_threshold_results = []

    for i, (depth, lr, iters, l2, rs, pos_weight) in enumerate(combinations, start=1):
        params = {
            "depth": depth,
            "learning_rate": lr,
            "iterations": iters,
            "l2_leaf_reg": l2,
            "random_strength": rs,
            "border_count": 128,
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "verbose": 0,
            "random_state": args.random_state,
            "class_weights": [1.0, pos_weight],
        }

        model = CatBoostClassifier(**params)
        model.fit(
            X_train_prepared,
            y_train,
            eval_set=(X_val_prepared, y_val),
            use_best_model=True,
            early_stopping_rounds=50,
            verbose=False,
        )

        val_proba = model.predict_proba(X_val_prepared)[:, 1]
        threshold_best, threshold_results = search_best_threshold(
            y_val,
            val_proba,
            min_recall=args.min_recall,
        )

        all_threshold_results.append(
            {
                "config_index": i,
                "params": {
                    "depth": depth,
                    "learning_rate": lr,
                    "iterations": iters,
                    "l2_leaf_reg": l2,
                    "random_strength": rs,
                    "class_weight_pos": pos_weight,
                },
                "best_threshold_result": threshold_best,
                "all_thresholds": threshold_results,
            }
        )

        search_score = (
            0.50 * threshold_best["accuracy"]
            + 0.25 * threshold_best["recall_1"]
            + 0.15 * threshold_best["f1_1"]
            + 0.10 * threshold_best["balanced_accuracy"]
        )

        if threshold_best["recall_1"] < args.min_recall:
            search_score -= 1.0

        print(
            f"[{i:03d}/{len(combinations)}] "
            f"acc={threshold_best['accuracy']:.4f} | "
            f"recall={threshold_best['recall_1']:.4f} | "
            f"precision={threshold_best['precision_1']:.4f} | "
            f"f1={threshold_best['f1_1']:.4f} | "
            f"thr={threshold_best['threshold']:.2f}"
        )

        if search_score > best_search_score:
            best_search_score = search_score
            best_model = model
            best_threshold = threshold_best["threshold"]
            best_val_metrics = threshold_best
            best_params = {
                "classifier__depth": depth,
                "classifier__learning_rate": lr,
                "classifier__iterations": iters,
                "classifier__l2_leaf_reg": l2,
                "classifier__random_strength": rs,
                "classifier__border_count": 128,
                "classifier__class_weights": [1.0, pos_weight],
            }

    if best_model is None or best_params is None or best_threshold is None or best_val_metrics is None:
        raise RuntimeError("Failed to select the best CatBoost configuration.")

    print("\nBest validation result:")
    print(json.dumps(best_val_metrics, indent=4, ensure_ascii=False))

    print("Best params:")
    for k, v in best_params.items():
        print(f"  {k}: {v}")

    y_test_proba = best_model.predict_proba(X_test_prepared)[:, 1]
    y_test_pred = (y_test_proba >= best_threshold).astype(int)

    test_metrics = calculate_metrics(y_test, y_test_pred, y_test_proba)
    print_results("CatBoost", test_metrics, y_test, y_test_pred)

    # Сумісне збереження для бекенду
    final_artifact = {
        "preprocessor": preprocessor,
        "classifier": best_model,
        "model": best_model,
        "selected_threshold": float(best_threshold),
        "threshold": float(best_threshold),
        "feature_engineering": None,
    }
    joblib.dump(final_artifact, models_dir / "catboost.joblib")

    save_results(
        output_dir=results_dir,
        model_name="CatBoost",
        metrics=test_metrics,
        y_true=y_test,
        y_pred=y_test_pred,
        best_params=best_params,
        selected_threshold=best_threshold,
        threshold_results=all_threshold_results,
        best_validation_metrics=best_val_metrics,
    )

    summary_path = results_dir / "summary.json"
    summary_data = {}

    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            try:
                summary_data = json.load(f)
            except json.JSONDecodeError:
                summary_data = {}

    summary_data["CatBoost"] = {
        "best_cv_metric": "custom_validation_search",
        "best_cv_score": float(best_search_score),
        "best_params": best_params,
        "selected_threshold": float(best_threshold),
        "best_validation_metrics": best_val_metrics,
        "test_metrics": test_metrics,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4, ensure_ascii=False)

    print("\nTraining completed.")
    print(f"Model saved to: {models_dir / 'catboost.joblib'}")
    print(f"Results saved to: {results_dir / 'catboost'}")


if __name__ == "__main__":
    main()