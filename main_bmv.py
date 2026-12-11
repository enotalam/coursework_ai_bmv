import numpy as np

from bmv_data import load_bmw
from cost import compute_cost
from gradient_descent import gradient_descent
from normal_equation import normal_equation


def add_ones(X):
    return np.hstack([np.ones((X.shape[0], 1)), X])


# ---------- метрики ----------
def mse(y, p):
    return float(np.mean((y - p) ** 2))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def show(name, y, p):
    print(f"  {name:<28} MSE={mse(y, p):>14,.0f}  RMSE={rmse(y, p):>8,.0f}  R²={r2(y, p):.4f}")

def fit_gd(Xb, y, alphas=(1.0, 0.5, 0.3, 0.1), num_iters=10000):
    best = None
    for a in alphas:
        with np.errstate(all="ignore"):
            theta, J = gradient_descent(Xb, y, np.zeros((Xb.shape[1], 1)), a, num_iters)
        print(f"  α={a:<5}  J_final={J[-1]:.6g}")
        if np.isfinite(J[-1]) and (best is None or J[-1] < best[1]):
            best = (theta, J[-1], a)
    if best is None:
        raise RuntimeError("Градиентный спуск разошёлся при всех α, уменьшите α.")
    return best


def experiment(title, X_train, X_test, y_train, y_test, log_target):
    print(f"\n===== {title} =====")
    Xb_train, Xb_test = add_ones(X_train), add_ones(X_test)

    to_model = np.log if log_target else (lambda v: v)
    from_model = np.exp if log_target else (lambda v: v)
    yt = to_model(y_train)

    print("Градиентный спуск, подбор α:")
    theta_gd, J_gd, alpha = fit_gd(Xb_train, yt)
    print(f"Лучшая α = {alpha}")

    theta_ne = normal_equation(Xb_train, yt)
    J_ne = compute_cost(Xb_train, yt, theta_ne)
    print(f"J (GD) = {J_gd:.6g},  J (NE) = {J_ne:.6g}")
    print(f"||θ_GD - θ_NE|| = {np.linalg.norm(theta_gd - theta_ne):.4e}")

    baseline = np.full_like(y_test, y_train.mean())
    print("Метрики в единицах цены:")
    show("Среднее по train (база)", y_test, baseline)
    for name, theta in (("Градиентный спуск", theta_gd), ("Нормальное уравнение", theta_ne)):
        show(f"{name}, train", y_train, from_model(Xb_train @ theta))
        show(f"{name}, test", y_test, from_model(Xb_test @ theta))
    return theta_ne


def main():
    X_train, X_test, y_train, y_test, names = load_bmw()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    experiment("Модель 1: цена как есть", X_train, X_test, y_train, y_test, log_target=False)
    theta = experiment("Модель 2: логарифм цены", X_train, X_test, y_train, y_test, log_target=True)

    print("\nСамые влияющие признаки (модель 2, нормальное уравнение):")
    order = np.argsort(-np.abs(theta[1:].ravel()))[:8]
    for i in order:
        print(f"  {names[i]:<28} θ = {theta[1 + i, 0]:+.4f}")


if __name__ == "__main__":
    main()