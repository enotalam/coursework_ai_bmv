import numpy as np

def normal_equation(X, y):
    # θ = (X^T·X)^(-1) · X^T · y
    return np.linalg.pinv(X.T @ X) @ X.T @ y