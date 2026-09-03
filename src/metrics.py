import numpy as np


def calculate_likelihood(model, x_train, y_train):

    likelihood = 1.0

    for x, y in zip(x_train, y_train):

        p = model.predict_proba(x)

        likelihood *= (
            (p ** y) *
            ((1 - p) ** (1 - y))
        )

    return likelihood


def calculate_nll(model, x_train, y_train):

    nll = 0.0

    for x, y in zip(x_train, y_train):

        p = model.predict_proba(x)

        # Numerical stability
        p = np.clip(p, 1e-15, 1 - 1e-15)

        nll -= (
            y * np.log(p)
            + (1 - y) * np.log(1 - p)
        )

    return nll