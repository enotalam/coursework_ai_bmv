import numpy as np

def compute_cost(X, y, theta):
    # J = 1/(2m) * sum((X·θ - y)^2)
    m = y.shape[0]
    residuals = X @ theta - y
    return (1.0 / (2 * m)) * np.sum(residuals ** 2)