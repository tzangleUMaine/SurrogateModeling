import numpy as np
import matplotlib.pyplot as plt
import model
import scipy.optimize
import scipy.linalg
import typing
import time

# Starting values of log10(theta) for the hyperparameter search
THETA_STARTS = (1.0, 0.0, -1.0, -2.0)


class Kriging(model.Model):
    def __init__(
        self,
        x_mat: np.ndarray[float],
        y_vec: np.ndarray[float],
        nugget: float = 1e-5,
        scale_input=False,
        bounds=None,
    ):
        # Set a timer to track training time
        t0 = time.perf_counter()

        super().__init__(x_mat, y_vec, bounds)
        self.scale_input = scale_input
        if scale_input:
            self.x = self.x_scale.transform(self.x)

        # Generate a matrix of theta elements of the same size as the dimensions
        self.diffs = np.abs(self.x[:, None, :] - self.x[None, :, :])

        self.nugget = nugget

        self.theta, self.p = self.calculate_hyper_params()

        self.mu, self.sigma, self.b, self.psi = self._calculate_kriging_constants(
            self.theta, self.p
        )

        self.training_time = time.perf_counter() - t0

    def calculate_hyper_params(self):
        # fun = lambda vars: (-self.calculate_mle(vars[: self.d], vars[self.d :]))
        assume_gaussian = True
        if assume_gaussian:
            bounds = [(-3, 3)] * self.d

            # The likelihood has several local optima, and no single start
            # finds the best one on every benchmark, so keep the best of several
            best_res = None
            for start in THETA_STARTS:
                x0 = np.full(self.d, start, dtype=float)
                logger = MinimizeLogger(self._objective_function2)
                res, history = logger.run(x0, method="L-BFGS-B", bounds=bounds)
                if best_res is None or res.fun < best_res.fun:
                    best_res = res
                    self.iter = logger.iter

            theta_opt = 10 ** best_res.x[: self.d]
            p_opt = np.ones(self.d, dtype=float) * 2.0
        else:
            x0 = np.zeros(self.d * 2, dtype=float)
            x0[self.d :] = 2
            bounds = [(-3, 3)] * self.d + [(1, 2)] * self.d

            logger = MinimizeLogger(self._objective_function)
            res, history = logger.run(x0, method="L-BFGS-B", bounds=bounds)
            self.iter = logger.iter

            theta_opt = 10 ** res.x[: self.d]
            p_opt = res.x[self.d :]
        return theta_opt, p_opt

    def _objective_function(self, vars):
        beta = vars[: self.d]
        p = vars[self.d :]

        # optimize theta as log10(theta)
        theta = 10**beta
        return -self.calculate_mle(theta, p)

    def _objective_function2(self, vars):
        beta = vars[: self.d]
        p = np.ones(self.d, dtype=float) * 2

        # optimize theta as log10(theta)
        theta = 10**beta
        return -self.calculate_mle(theta, p)

    def calculate_mle(self, theta, p):

        psi = self._calculate_correlation(theta, p, self.diffs)
        psi += np.eye(self.n) * self.nugget

        try:
            L = np.linalg.cholesky(psi)
        except np.linalg.LinAlgError:
            print("Error in Cholesky Decomp")
            return -1e20  # invalid region for optimizer

        ones = np.ones((self.n, 1))

        # solve Ψ⁻¹y
        alpha = scipy.linalg.cho_solve((L, True), self.y)

        # solve Ψ⁻¹1
        beta = scipy.linalg.cho_solve((L, True), ones)

        mu = (ones.T @ alpha) / (ones.T @ beta)
        r = self.y - ones * mu
        gamma = scipy.linalg.cho_solve((L, True), r)
        sigma2 = (r.T @ gamma) / self.n
        logdet = 2 * np.sum(np.log(np.diag(L)))

        mle = -0.5 * (self.n * np.log(sigma2) + logdet)
        return mle.item()

    def _calculate_kriging_constants(self, theta, p):

        psi = self._calculate_correlation(theta, p, self.diffs)
        psi += np.eye(self.n) * self.nugget

        # A failure here means no start found a valid theta
        L = np.linalg.cholesky(psi)

        ones = np.ones((self.n, 1))

        # solve Ψ⁻¹y
        alpha = scipy.linalg.cho_solve((L, True), self.y)

        # solve Ψ⁻¹1
        beta = scipy.linalg.cho_solve((L, True), ones)

        mu = (ones.T @ alpha) / (ones.T @ beta)
        r = self.y - ones * mu
        b = scipy.linalg.cho_solve((L, True), r)
        sigma2 = (r.T @ b) / self.n

        return mu, sigma2, b, psi

    def _calculate_correlation(self, theta, p, diffs):

        # Use the power vector for each of the difference matrix elements
        diffs_powered = diffs ** p[np.newaxis, np.newaxis, :]

        # Multiply each element by the theta vector
        psi = np.tensordot(diffs_powered, theta, axes=([2], [0]))

        # Take the negative exponent of the psi matrix
        psi = np.exp(-psi)

        return psi

    def evaluate(self, x_new, scale=False):
        # Scale x input if necessary
        if self.scale_input:
            x_new = self.x_scale.transform(x_new)

        diff_x_new = np.abs(x_new[:, None, :] - self.x[None, :, :])

        psi_new = self._calculate_correlation(self.theta, self.p, diff_x_new)
        y_hat = psi_new @ self.b + self.mu

        return y_hat


class DiffKriging(Kriging):

    def __init__(self, x_mat, yh, yl, nugget=1e-7):

        self.x = x_mat

        # Skips Model.__init__, so x is never scaled and evaluate() takes it as is
        self.scale_input = False

        # Store the size of the inputs
        self.n, self.d = np.shape(self.x)

        self.diffs = np.abs(self.x[:, None, :] - self.x[None, :, :])

        self.nugget = nugget

        # Set the high fidelity and low fidelity data
        self.yh = yh
        self.yl = yl

        self.theta, self.p, self.scale_factor = self.calculate_hyper_params()

        self.mu, self.sigma, self.b, self.psi = self._calculate_kriging_constants(
            self.theta, self.p
        )

    def calculate_hyper_params(self):

        # Set Bounds
        bounds = [(-3, 3)] * self.d  # Bounds for theta values
        bounds = bounds + [(1, 2)] * self.d  # Bounds for p values
        bounds = bounds + [(1e-3, None)]  # Bounds for scale factor

        # Keep the best of several starts, as Kriging does. A single start at
        # log10(theta) = 1 fails in high dimensions: with x in [-1, 1], theta = 10
        # makes every sample uncorrelated, the likelihood is flat there, and
        # L-BFGS-B stops after a few steps without fitting the difference.
        best_res = None
        for start in THETA_STARTS:
            x0 = np.full(self.d * 2 + 1, start, dtype=float)
            x0[self.d : -1] = 2  # p
            x0[-1] = 1  # scale factor
            logger = MinimizeLogger(self._objective_function)
            res, _ = logger.run(x0, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res
                self.iter = logger.iter

        theta_opt = 10 ** best_res.x[: self.d]
        p_opt = best_res.x[self.d : -1]
        scale_factor_opt = best_res.x[-1]

        # calculate_mle sets self.y on every call, so it holds the last value
        # the optimizer tried; reset it to the chosen scale factor
        self.y = self.yh - scale_factor_opt * self.yl
        return theta_opt, p_opt, scale_factor_opt

    def _objective_function(self, vars):
        beta = vars[: self.d]
        p = vars[self.d : -1]
        scale_factor = vars[-1]

        # optimize theta as log10(theta)
        theta = 10**beta
        return -self.calculate_mle(theta, p, scale_factor)

    def calculate_mle(self, theta, p, scale_factor):

        self.y = self.yh - scale_factor * self.yl

        return Kriging.calculate_mle(self, theta, p)


class MinimizeLogger:
    def __init__(self, func, grad=None):
        self.func = func
        self.grad = grad
        self.history = []
        self.iter = 0

    def wrapped_func(self, x):
        f = self.func(x)
        return f

    def wrapped_grad(self, x):
        if self.grad is None:
            return None
        return self.grad(x)

    def callback(self, xk):
        record = {"iter": self.iter, "x": xk.copy(), "f": self.func(xk)}

        if self.grad is not None:
            record["grad"] = self.grad(xk)

        self.history.append(record)
        self.iter += 1

    def run(self, x0, **minimize_kwargs):
        result = scipy.optimize.minimize(
            self.wrapped_func,
            x0,
            jac=self.wrapped_grad if self.grad else None,
            callback=self.callback,
            **minimize_kwargs
        )

        return result, self.history
