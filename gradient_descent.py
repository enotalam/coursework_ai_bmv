import numpy as np
from cost import compute_cost

def gradient_descent(X, y, theta, alpha, num_iters):
    # theta := theta - alpha/m * X^T · (X·θ - y)
    m = y.shape[0]
    J_history = np.zeros(num_iters)
    for i in range(num_iters):
        residuals = X @ theta - y
        theta = theta - (alpha / m) * (X.T @ residuals)
        J_history[i] = compute_cost(X, y, theta)
    return theta, J_history