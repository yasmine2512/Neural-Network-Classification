import matplotlib.pyplot as plt


def plot_decision_function(x, f, x_train, y_train):

    plt.figure(figsize=(8, 5))

    plt.plot(x, f, label="f(x)")

    plt.axhline(
        0,
        color="red",
        linestyle="--",
        label="f(x)=0 (Decision Boundary)"
    )

    plt.scatter(
        x_train[y_train == 0],
        [0] * sum(y_train == 0),
        color="blue",
        label="Class 0",
        zorder=5
    )

    plt.scatter(
        x_train[y_train == 1],
        [0] * sum(y_train == 1),
        color="green",
        label="Class 1",
        zorder=5
    )

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Function f(x) and its Decision Boundary")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "outputs/function_decision_boundary.png",
        dpi=300
    )

    plt.show()


def plot_sigmoid_output(x, p, x_train, y_train):

    plt.figure(figsize=(8, 5))

    plt.plot(x, p, label="P(y=1|x)")

    plt.scatter(
        x_train,
        y_train,
        color="black",
        label="Training Data",
        zorder=5
    )

    plt.xlabel("x")
    plt.ylabel("P(y=1|x)")
    plt.title("Sigmoid Output with Training Points")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "outputs/sigmoid_output.png",
        dpi=300
    )

    plt.show()


def plot_likelihood(beta1_values, likelihoods, best_beta1):

    plt.figure(figsize=(7, 4))

    plt.plot(beta1_values, likelihoods)

    plt.axvline(
        best_beta1,
        color="red",
        linestyle="--",
        label=f"Maximum at β₁={best_beta1:.2f}"
    )

    plt.xlabel("β₁")
    plt.ylabel("Likelihood")
    plt.title("Likelihood vs β₁")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "outputs/likelihood_vs_beta1.png",
        dpi=300
    )

    plt.show()


def plot_nll(beta1_values, nlls, best_beta1):

    plt.figure(figsize=(7, 4))

    plt.plot(beta1_values, nlls)

    plt.axvline(
        best_beta1,
        color="red",
        linestyle="--",
        label=f"Minimum at β₁={best_beta1:.2f}"
    )

    plt.xlabel("β₁")
    plt.ylabel("Negative Log-Likelihood")
    plt.title("NLL vs β₁")

    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        "outputs/nll_vs_beta1.png",
        dpi=300
    )

    plt.show()