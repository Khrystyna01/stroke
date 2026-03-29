import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_path(project_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = (project_root / path).resolve()
    return path


def build_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def clean_feature_names(feature_names: list[str]) -> list[str]:
    cleaned = []
    for name in feature_names:
        if name.startswith("num__"):
            cleaned.append(name.replace("num__", ""))
        elif name.startswith("bin__"):
            cleaned.append(name.replace("bin__", ""))
        elif name.startswith("cat__"):
            cleaned.append(name.replace("cat__", ""))
        else:
            cleaned.append(name)
    return cleaned


def print_block(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_dataframe_preview(df: pd.DataFrame, title: str, n: int = 5) -> None:
    print_block(title)
    print(f"Shape: {df.shape}")
    print(df.head(n).to_string())


def print_missing_values(df: pd.DataFrame, title: str = "MISSING VALUES") -> None:
    print_block(title)
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if missing.empty:
        print("No missing values found.")
    else:
        print(missing.to_string())


def print_class_distribution(y: pd.Series, title: str) -> None:
    print_block(title)
    counts = y.value_counts().sort_index()
    shares = (y.value_counts(normalize=True).sort_index() * 100).round(2)

    print("Counts:")
    print(counts.to_string())
    print("\nPercent:")
    for cls, pct in shares.items():
        print(f"{cls}: {pct:.2f}%")


def save_split(X_part: pd.DataFrame, y_part: pd.Series, target_col: str, save_path: Path) -> None:
    df_part = X_part.copy()
    df_part[target_col] = y_part.values
    df_part.to_csv(save_path, index=False)


def build_preprocessor(
    numeric_features: list[str],
    binary_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )

    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", build_one_hot_encoder()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("bin", binary_pipeline, binary_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare stroke dataset")
    parser.add_argument(
        "--input_path",
        type=str,
        default="data/raw/healthcare-dataset-stroke-data.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/prepared",
    )
    parser.add_argument(
        "--target_col",
        type=str,
        default="stroke",
    )
    parser.add_argument(
        "--drop_cols",
        type=str,
        default="id",
        help="Comma-separated columns to drop",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--val_size",
        type=float,
        default=0.2,
        help="Validation size from the full dataset.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise ValueError("--test_size must be between 0 and 1.")
    if not 0 < args.val_size < 1:
        raise ValueError("--val_size must be between 0 and 1.")
    if args.test_size + args.val_size >= 1:
        raise ValueError("The sum of test_size and val_size must be less than 1.")

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    input_path = resolve_path(project_root, args.input_path)
    output_dir = resolve_path(project_root, args.output_dir)

    ensure_dir(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    print_dataframe_preview(df, "1. INITIAL DATASET")

    drop_cols = [col.strip() for col in args.drop_cols.split(",") if col.strip()]
    existing_drop_cols = [col for col in drop_cols if col in df.columns]

    if existing_drop_cols:
        df = df.drop(columns=existing_drop_cols)

    print_dataframe_preview(df, "2. DATASET AFTER DROPPING UNUSED COLUMNS")
    print(f"\nDropped columns: {existing_drop_cols if existing_drop_cols else 'None'}")

    if args.target_col not in df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in dataset.")

    print_missing_values(df, "3. MISSING VALUES IN FULL DATASET")
    print_class_distribution(df[args.target_col], "4. CLASS DISTRIBUTION IN FULL DATASET")

    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    relative_val_size = args.val_size / (1.0 - args.test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=args.random_state,
        stratify=y_temp,
    )

    print_block("5. DATA SPLIT")
    print(f"Train shape:      {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")
    print(f"Test shape:       {X_test.shape}")

    print_class_distribution(y_train, "6. TRAIN CLASS DISTRIBUTION")
    print_class_distribution(y_val, "7. VALIDATION CLASS DISTRIBUTION")
    print_class_distribution(y_test, "8. TEST CLASS DISTRIBUTION")

    numeric_features = ["age", "avg_glucose_level", "bmi"]
    binary_features = ["hypertension", "heart_disease"]
    categorical_features = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

    missing_expected_columns = [
        col
        for col in numeric_features + binary_features + categorical_features
        if col not in X_train.columns
    ]
    if missing_expected_columns:
        raise ValueError(f"Missing expected columns: {missing_expected_columns}")

    print_block("9. FEATURE GROUPS")
    print(f"Numeric features:     {numeric_features}")
    print(f"Binary features:      {binary_features}")
    print(f"Categorical features: {categorical_features}")

    preprocessor = build_preprocessor(
        numeric_features=numeric_features,
        binary_features=binary_features,
        categorical_features=categorical_features,
    )
    preprocessor.fit(X_train)

    transformed_feature_names = clean_feature_names(
        preprocessor.get_feature_names_out().tolist()
    )

    encoded_full_preview = preprocessor.transform(df.drop(columns=[args.target_col]).head(5))
    encoded_full_preview_df = pd.DataFrame(
        encoded_full_preview,
        columns=transformed_feature_names,
    )
    encoded_full_preview_df[args.target_col] = df[args.target_col].head(5).values

    print_dataframe_preview(
        encoded_full_preview_df,
        "10. DATASET AFTER DROPPING ID AND ONE-HOT ENCODING",
    )

    encoded_train_preview = preprocessor.transform(X_train.head(5))
    encoded_train_preview_df = pd.DataFrame(
        encoded_train_preview,
        columns=transformed_feature_names,
    )

    print_dataframe_preview(
        encoded_train_preview_df,
        "11. TRAIN PREVIEW AFTER FULL PREPROCESSING",
    )

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    preprocessor_path = output_dir / "preprocessor.joblib"
    feature_info_path = output_dir / "feature_info.json"
    encoded_full_preview_path = output_dir / "encoded_full_preview.csv"
    encoded_train_preview_path = output_dir / "preprocessed_preview.csv"

    save_split(X_train, y_train, args.target_col, train_path)
    save_split(X_val, y_val, args.target_col, val_path)
    save_split(X_test, y_test, args.target_col, test_path)

    joblib.dump(preprocessor, preprocessor_path)
    encoded_full_preview_df.to_csv(encoded_full_preview_path, index=False)
    encoded_train_preview_df.to_csv(encoded_train_preview_path, index=False)

    feature_info = {
        "target_col": args.target_col,
        "numeric_features": numeric_features,
        "binary_features": binary_features,
        "categorical_features": categorical_features,
        "transformed_feature_names": transformed_feature_names,
        "dropped_columns": existing_drop_cols,
        "encoding_method": "One-Hot Encoding",
    }

    with open(feature_info_path, "w", encoding="utf-8") as f:
        json.dump(feature_info, f, indent=4, ensure_ascii=False)

    print_block("12. SAVED FILES")
    print(f"Train file:                {train_path}")
    print(f"Validation file:           {val_path}")
    print(f"Test file:                 {test_path}")
    print(f"Preprocessor file:         {preprocessor_path}")
    print(f"Feature info file:         {feature_info_path}")
    print(f"Encoded full preview:      {encoded_full_preview_path}")
    print(f"Encoded train preview:     {encoded_train_preview_path}")


if __name__ == "__main__":
    main()








#
# import argparse
# from pathlib import Path
#
# import pandas as pd
# from sklearn.model_selection import train_test_split
#
#
# def ensure_dir(path: Path) -> None:
#     path.mkdir(parents=True, exist_ok=True)
#
#
# def main() -> None:
#     parser = argparse.ArgumentParser(description="Prepare stroke dataset")
#     parser.add_argument(
#         "--input_path",
#         type=str,
#         default="data/raw/healthcare-dataset-stroke-data.csv"
#     )
#     parser.add_argument(
#         "--output_dir",
#         type=str,
#         default="data/prepared"
#     )
#     parser.add_argument(
#         "--target_col",
#         type=str,
#         default="stroke"
#     )
#     parser.add_argument(
#         "--drop_cols",
#         type=str,
#         default="id",
#         help="Comma-separated columns to drop"
#     )
#     parser.add_argument(
#         "--test_size",
#         type=float,
#         default=0.2
#     )
#     parser.add_argument(
#         "--random_state",
#         type=int,
#         default=42
#     )
#
#     args = parser.parse_args()
#
#     script_dir = Path(__file__).resolve().parent
#     project_root = script_dir.parent
#
#     input_path = Path(args.input_path)
#     if not input_path.is_absolute():
#         input_path = (project_root / input_path).resolve()
#
#     output_dir = Path(args.output_dir)
#     if not output_dir.is_absolute():
#         output_dir = (project_root / args.output_dir).resolve()
#
#     ensure_dir(output_dir)
#
#     if not input_path.exists():
#         raise FileNotFoundError(f"Input file not found: {input_path}")
#
#     df = pd.read_csv(input_path)
#     print(f"Initial shape: {df.shape}")
#
#     drop_cols = [col.strip() for col in args.drop_cols.split(",") if col.strip()]
#     existing_drop_cols = [col for col in drop_cols if col in df.columns]
#     if existing_drop_cols:
#         df = df.drop(columns=existing_drop_cols)
#         print(f"Dropped columns: {existing_drop_cols}")
#
#     if args.target_col not in df.columns:
#         raise ValueError(f"Target column '{args.target_col}' not found in dataset.")
#
#     X = df.drop(columns=[args.target_col])
#     y = df[args.target_col]
#
#     X_train, X_test, y_train, y_test = train_test_split(
#         X,
#         y,
#         test_size=args.test_size,
#         random_state=args.random_state,
#         stratify=y
#     )
#
#     train_df = X_train.copy()
#     train_df[args.target_col] = y_train.values
#
#     test_df = X_test.copy()
#     test_df[args.target_col] = y_test.values
#
#     train_path = output_dir / "train.csv"
#     test_path = output_dir / "test.csv"
#
#     train_df.to_csv(train_path, index=False)
#     test_df.to_csv(test_path, index=False)
#
#     print(f"Train shape: {train_df.shape}")
#     print(f"Test shape: {test_df.shape}")
#     print("\nClass distribution:")
#     print("Train:")
#     print(y_train.value_counts().sort_index())
#     print("Test:")
#     print(y_test.value_counts().sort_index())
#
#     print(f"\nSaved train to: {train_path}")
#     print(f"Saved test to: {test_path}")
#
#
# if __name__ == "__main__":
#     main()
#
#
