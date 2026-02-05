# authors: Julian, Sean, Abby
# Math 73

import numpy as np


def interval_bisection(
    objective_fn, gradient_fn, position, direction,
    step_lo, step_hi,
    objective_at_origin, slope_at_origin, armijo_coeff, curvature_coeff,
    max_iterations=20
):
    """
    bisection refinement for strong wolfe conditions within a bracketed interval.
    iteratively narrows [step_lo, step_hi] until curvature condition is satisfied.
    """
    for _ in range(max_iterations):
        step_mid = 0.5 * (step_lo + step_hi)
        position_mid = position + step_mid * direction
        objective_mid = objective_fn(position_mid)

        position_lo = position + step_lo * direction
        objective_lo = objective_fn(position_lo)

        # armijo condition at midpoint
        if (objective_mid > objective_at_origin + armijo_coeff * step_mid * slope_at_origin) or (objective_mid >= objective_lo):
            step_hi = step_mid
        else:
            gradient_mid = gradient_fn(position_mid)
            slope_mid = np.dot(gradient_mid, direction)

            # strong wolfe curvature condition
            if abs(slope_mid) <= -curvature_coeff * slope_at_origin:
                return step_mid

            # adjust bracket based on slope sign
            if slope_mid * (step_hi - step_lo) >= 0:
                step_hi = step_lo

            step_lo = step_mid

    return step_mid


def strong_wolfe_search(
    objective_fn, gradient_fn, position, direction,
    initial_step=1.0,
    armijo_coeff=1e-4,
    curvature_coeff=0.9,
    max_iterations=20
):
    """
    line search satisfying strong wolfe conditions.
    ensures sufficient decrease and curvature for convergence guarantees.
    """
    objective_initial = objective_fn(position)
    gradient_initial = gradient_fn(position)
    slope_initial = np.dot(gradient_initial, direction)

    if slope_initial >= 0:
        raise ValueError("search direction is not a descent direction")

    step_prev = 0.0
    step_current = initial_step
    objective_prev = objective_initial

    for iteration in range(max_iterations):
        position_trial = position + step_current * direction
        objective_trial = objective_fn(position_trial)

        # armijo condition check
        armijo_threshold = objective_initial + armijo_coeff * step_current * slope_initial

        if (objective_trial > armijo_threshold) or (iteration != 0 and objective_trial >= objective_prev):
            return interval_bisection(
                objective_fn, gradient_fn, position, direction,
                step_prev, step_current,
                objective_initial, slope_initial, armijo_coeff, curvature_coeff
            )

        gradient_trial = gradient_fn(position_trial)
        slope_trial = np.dot(gradient_trial, direction)

        # strong wolfe curvature condition
        if abs(slope_trial) <= -curvature_coeff * slope_initial:
            return step_current

        # slope sign indicates we've passed a minimum
        if slope_trial >= 0:
            return interval_bisection(
                objective_fn, gradient_fn, position, direction,
                step_current, step_prev,
                objective_initial, slope_initial, armijo_coeff, curvature_coeff
            )

        step_prev = step_current
        objective_prev = objective_trial
        step_current *= 2

    return step_current


def steepest_descent_solver(
    objective_fn, gradient_fn, initial_params,
    convergence_tol=1e-9, max_iterations=50
):
    """
    gradient descent with strong wolfe line search.
    terminates when gradient norm falls below tolerance.
    """
    params = initial_params.copy()

    for iteration in range(max_iterations):
        grad = gradient_fn(params)
        grad_magnitude = np.linalg.norm(grad)

        print(
            f"iteration: {iteration}"
            f"params = {params}"
            f"f(x) = {objective_fn(params)}"
            f"||grad|| = {grad_magnitude}"
        )

        if grad_magnitude <= convergence_tol:
            print('converged')
            break

        search_direction = -grad
        step_size = strong_wolfe_search(objective_fn, gradient_fn, params, search_direction)
        params = params + step_size * search_direction

    return params
