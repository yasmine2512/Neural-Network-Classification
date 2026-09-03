import numpy as np
import os
from data.dataset import (x_train,y_train,beta0,omega0,omega1)

from src.model import NeuralNetwork
from src.metrics import calculate_likelihood, calculate_nll
from src.optimization import optimize_beta1

from src.visualization import (
    plot_decision_function,
    plot_sigmoid_output,
    plot_likelihood,
    plot_nll
)


def main():
    os.makedirs("outputs", exist_ok=True)
    beta1 = 2.6

    model = NeuralNetwork(
        beta0=beta0,
        omega0=omega0,
        omega1=omega1,
        beta1=beta1
    )

    x = np.arange(0, 1.01, 0.01)

    # Forward propagation
    f = model.linear_output(x)
    p = model.predict_proba(x)

    plot_decision_function(x,f,x_train,y_train)

    plot_sigmoid_output(x,p,x_train,y_train)

    likelihood = calculate_likelihood(model,x_train,y_train)

    nll = calculate_nll(model,x_train,y_train)
    print(f"Likelihood (beta1 = {beta1}): {likelihood}")
    print(f"Negative Log-Likelihood: {nll}")

    beta1_values = np.linspace(-10, 10, 200)

    results = optimize_beta1(beta1_values,NeuralNetwork,beta0,omega0,omega1,x_train,y_train)

    print(f"Beta1 that maximizes Likelihood: "f"{results['best_beta1_likelihood']:.4f}")

    print(f"Beta1 that minimizes NLL: "f"{results['best_beta1_nll']:.4f}")

    plot_likelihood(results["beta1_values"],
        results["likelihoods"],
        results["best_beta1_likelihood"])

    plot_nll(results["beta1_values"],
        results["nlls"],
        results["best_beta1_nll"])


if __name__ == "__main__":
    main()