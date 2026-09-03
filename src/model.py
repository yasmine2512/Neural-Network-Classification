import numpy as np
from src.activations import relu, sigmoid


class NeuralNetwork:

    def __init__(self, beta0, omega0, omega1, beta1):
        self.beta0 = beta0
        self.omega0 = omega0
        self.omega1 = omega1
        self.beta1 = beta1


    def hidden_layer(self, x):

        H = np.array([
            relu(self.beta0[j] + self.omega0[j] * x)
            for j in range(len(self.beta0))
        ])

        return H


    def linear_output(self, x):

        H = self.hidden_layer(x)

        return self.beta1 + np.dot(self.omega1, H)


    def predict_proba(self, x):

        f = self.linear_output(x)

        return sigmoid(f)