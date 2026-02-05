# authors: Julian, Sean, Abby
# Math 73

import numpy as np


def compute_objective(params, features_turnover, features_volatility, targets, penalty):
    """
    ridge-regularized least squares objective for transaction cost modeling.
    uses bilinear features: intercept, turnover, volatility, and their interaction.
    """
    predictions = (params[0] +
                  params[1] * features_turnover +
                  params[2] * features_volatility +
                  params[3] * features_turnover * features_volatility)

    residuals = predictions - targets
    loss = 0.5 * np.sum(residuals ** 2)
    regularization = (penalty / 2) * np.sum(params ** 2)

    return loss + regularization


def compute_gradient(params, features_turnover, features_volatility, targets, penalty):
    """
    analytical gradient of the regularized objective.
    design matrix includes [1, turnover, volatility, turnover*volatility].
    """
    design_matrix = np.column_stack([
        np.ones(len(targets)),
        features_turnover,
        features_volatility,
        features_turnover * features_volatility
    ])

    predictions = design_matrix @ params
    residuals = predictions - targets
    grad = design_matrix.T @ residuals + penalty * params

    return grad
