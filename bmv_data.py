from pathlib import Path

import numpy as np
import pandas as pd

CATEGORICAL = ["model", "transmission", "fuelType"]
NUMERIC = ["year", "mileage", "tax", "mpg", "engineSize"]
TARGET = "price"
DEFAULT_PATH = Path(__file__).with_name("bmw.csv")


def read_bmw(path=DEFAULT_PATH):
    df = pd.read_csv(path)
    for col in CATEGORICAL:
        df[col] = df[col].str.strip()
    return df


def load_bmw(path=DEFAULT_PATH, test_size=0.2, seed=42):
    df = read_bmw(path).drop_duplicates().reset_index(drop=True)

    dummies = pd.get_dummies(df[CATEGORICAL], drop_first=True, dtype=float)

    X_num = df[NUMERIC].to_numpy(dtype=float)
    X_cat = dummies.to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float).reshape(-1, 1)

    idx = np.random.default_rng(seed).permutation(len(df))
    n_test = int(len(df) * test_size)
    test, train = idx[:n_test], idx[n_test:]

    mu = X_num[train].mean(axis=0)
    sigma = X_num[train].std(axis=0, ddof=1)
    sigma[sigma == 0] = 1.0
    X_num = (X_num - mu) / sigma

    X = np.hstack([X_num, X_cat])
    names = NUMERIC + list(dummies.columns)
    return X[train], X[test], y[train], y[test], names


if __name__ == "__main__":
    df = read_bmw()
    print("Размер:", df.shape)
    print("\nТипы столбцов:\n", df.dtypes, sep="")
    print("\nПропуски:\n", df.isna().sum(), sep="")
    print("\nПолных дубликатов:", df.duplicated().sum())
    print("\nОписание чисел:\n", df.describe().T, sep="")
    for col in CATEGORICAL:
        print(f"\n{col}:\n{df[col].value_counts()}")

    X_train, X_test, y_train, y_test, names = load_bmw()
    print("\nTrain:", X_train.shape, " Test:", X_test.shape)