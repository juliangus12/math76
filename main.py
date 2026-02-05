# authors: Julian, Sean, Abby
# Math 76 


import numpy as np
from model import compute_objective, compute_gradient
from optimizer import steepest_descent_solver


TURNOVER_DATA = np.array([.10, .15, .20, .25, .30])
VOLATILITY_DATA = np.array([.40, .50, .60, .55, .45])
COST_DATA = np.array([8.5, 9.8, 11.2, 11.5, 12])
REGULARIZATION_WEIGHT = 0.1


def objective_wrapper(params):
    return compute_objective(params, TURNOVER_DATA, VOLATILITY_DATA, COST_DATA, REGULARIZATION_WEIGHT)


def gradient_wrapper(params):
    return compute_gradient(params, TURNOVER_DATA, VOLATILITY_DATA, COST_DATA, REGULARIZATION_WEIGHT)


if __name__ == "__main__":
    starting_params = np.array([0.0, 0.0, 0.0, 0.0])

    print(f"initial objective: {objective_wrapper(starting_params)}")
    print(f"initial gradient: {gradient_wrapper(starting_params)}")

    optimal_params = steepest_descent_solver(objective_wrapper, gradient_wrapper, starting_params)

    print(f"\noptimal parameters: {optimal_params}")
