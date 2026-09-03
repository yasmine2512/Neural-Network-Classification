import numpy as np
from src.metrics import calculate_likelihood, calculate_nll


def optimize_beta1(
    beta1_values,
    model_class,
    beta0,
    omega0,
    omega1,
    x_train,
    y_train
):

    likelihoods = []
    nlls = []

    for beta1 in beta1_values:

        model = model_class(
            beta0=beta0,
            omega0=omega0,
            omega1=omega1,
            beta1=beta1
        )

        likelihood = calculate_likelihood(
            model,
            x_train,
            y_train
        )

        nll = calculate_nll(
            model,
            x_train,
            y_train
        )

        likelihoods.append(likelihood)
        nlls.append(nll)

    best_likelihood_index = np.argmax(likelihoods)
    best_nll_index = np.argmin(nlls)

    return {
        "beta1_values": beta1_values,
        "likelihoods": likelihoods,
        "nlls": nlls,

        "best_beta1_likelihood":
            beta1_values[best_likelihood_index],

        "best_beta1_nll":
            beta1_values[best_nll_index]
    }