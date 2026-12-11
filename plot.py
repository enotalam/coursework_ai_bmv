from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bmv_data import load_bmw, NUMERIC
from cost import compute_cost
from gradient_descent import gradient_descent
from normal_equation import normal_equation

CSV = Path(__file__).with_name("bmw.csv")
OUT = Path(__file__).with_name("plots")
OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    print("сохранено:", OUT / name)


raw = pd.read_csv(CSV).drop_duplicates()

#1. Распределение цены и её логарифма
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(raw["price"], bins=50, color="gray", edgecolor="black")
ax[0].set_title("Цена")
ax[0].set_xlabel("price, £")
ax[0].set_ylabel("Число автомобилей")
ax[1].hist(np.log(raw["price"]), bins=50, color="gray", edgecolor="black")
ax[1].set_title("Логарифм цены")
ax[1].set_xlabel("ln(price)")
save(fig, "1_price_distribution.png")

#2. Нормализация: признаки до и после z-преобразования
try:
    X_train, X_test, y_train, y_test, names = load_bmw(CSV, clean_data=False, verbose=False)
except TypeError:  # старая версия load_bmw без параметра clean_data
    X_train, X_test, y_train, y_test, names = load_bmw(CSV)
names = list(names)
show_cols = ["year", "mileage", "mpg"]
fig, ax = plt.subplots(2, 3, figsize=(11, 6))
for j, col in enumerate(show_cols):
    ax[0, j].hist(raw[col], bins=40, color="gray", edgecolor="black")
    ax[0, j].set_title(f"{col}: до нормализации")
    ax[1, j].hist(X_train[:, names.index(col)], bins=40, color="0.35", edgecolor="black")
    ax[1, j].set_title(f"{col}: после (μ = 0, σ = 1)")
save(fig, "2_normalization.png")

#3. Связь цены с основными признаками
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, col in zip(ax, ["year", "mileage", "engineSize"]):
    a.scatter(raw[col], raw["price"], s=4, alpha=0.3, color="black")
    a.set_xlabel(col)
    a.set_ylabel("price, £")
save(fig, "3_price_vs_features.png")

#4. Сходимость градиентного спуска (логарифм цены)
Xb = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
y_log = np.log(y_train)
iters = 3000
fig, ax = plt.subplots(figsize=(7, 4.5))
for alpha, style in [(0.1, ":"), (0.3, "--"), (0.5, "-")]:
    _, hist = gradient_descent(Xb, y_log, np.zeros((Xb.shape[1], 1)), alpha, iters)
    ax.plot(hist, style, color="black", label=f"α = {alpha}")
theta_ne = normal_equation(Xb, y_log)
ax.axhline(compute_cost(Xb, y_log, theta_ne), color="gray", lw=1, label="нормальное уравнение")
ax.set_yscale("log")
ax.set_xlabel("Итерация")
ax.set_ylabel("J(θ)")
ax.legend()
save(fig, "4_convergence.png")

#5. Предсказание и остатки на тесте (логарифм цены, нормальное уравнение)
Xt = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
pred = np.exp(Xt @ theta_ne).ravel()
real = y_test.ravel()
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].scatter(real, pred, s=4, alpha=0.4, color="black")
lim = [0, max(real.max(), pred.max())]
ax[0].plot(lim, lim, color="gray")
ax[0].set_xlabel("Реальная цена, £")
ax[0].set_ylabel("Предсказанная цена, £")
ax[1].hist(real - pred, bins=50, color="gray", edgecolor="black")
ax[1].set_xlabel("Ошибка (реальная – предсказанная), £")
ax[1].set_ylabel("Число автомобилей")
save(fig, "5_prediction.png")

plt.show()