# Neural Network Likelihood and NLL Optimization

A Python project that implements a simple neural network from scratch using NumPy and analyzes how the output bias parameter affects the Likelihood and Negative Log-Likelihood (NLL) of a binary classification model.

The project focuses on understanding the mathematical foundations behind neural networks, binary classification, activation functions, likelihood maximization, and loss minimization.

## Overview

This project implements a small neural network with:

* A single input variable
* Three hidden neurons
* ReLU activation in the hidden layer
* A linear output function
* Sigmoid activation for binary classification

The model is evaluated on a small binary classification dataset. The project analyzes the relationship between:

* Likelihood maximization
* Negative Log-Likelihood minimization
* The output bias parameter β₁

The optimal value of β₁ is found using a numerical grid search.

## Neural Network Architecture

The network follows the architecture:

```text
Input x
   │
   ▼
Hidden Layer (3 neurons)
ReLU Activation
   │
   ▼
Linear Combination
   │
   ▼
Sigmoid
   │
   ▼
P(y = 1 | x)
```

The hidden layer is computed as:

```text
h_j(x) = ReLU(β₀ⱼ + ω₀ⱼx)
```

The linear output function is:

```text
f(x) = β₁ + Σ ω₁ⱼhⱼ(x)
```

The final probability is obtained using the sigmoid function:

```text
P(y = 1 | x) = σ(f(x))
```

where:

```text
σ(z) = 1 / (1 + e⁻ᶻ)
```

## Features

* Manual implementation of ReLU and Sigmoid activation functions
* Forward propagation through a simple neural network
* Binary classification probability estimation
* Visualization of the decision function
* Visualization of sigmoid output probabilities
* Likelihood calculation
* Negative Log-Likelihood (NLL) calculation
* Numerical optimization of the β₁ parameter
* Comparison between Likelihood maximization and NLL minimization

## Project Structure

```text
Neural-Network-Classification/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── main.py
│
├── data/
│   ├── __init__.py
│   └── dataset.py
│
├── src/
│   ├── __init__.py
│   ├── activations.py
│   ├── model.py
│   ├── metrics.py
│   ├── optimization.py
│   ├── evaluation.py
│   └── visualization.py
│
└── outputs/
    ├── function_decision_boundary.png
    ├── sigmoid_output.png
    ├── likelihood_vs_beta1.png
    └── nll_vs_beta1.png
```

## Usage

Run the main program:

```bash
python main.py
```

The program will:

1. Initialize the neural network parameters.
2. Compute the hidden layer using ReLU activation.
3. Compute the linear decision function.
4. Apply the sigmoid function to obtain classification probabilities.
5. Calculate the Likelihood and Negative Log-Likelihood.
6. Search for the optimal β₁ value.
7. Generate visualizations of the model and optimization process.

## Visualizations

### Decision Function and Decision Boundary

The following visualization shows the neural network decision function f(x), the decision boundary where f(x) = 0, and the training samples.

![Decision Function](outputs/function_decision_boundary.png)

### Sigmoid Output

The sigmoid output represents the probability of belonging to Class 1.

![Sigmoid Output](outputs/sigmoid_output.png)

### Likelihood vs β₁

This visualization shows how the Likelihood changes as the β₁ parameter varies.

The optimal β₁ corresponds to the maximum Likelihood.

![Likelihood vs Beta1](outputs/likelihood_vs_beta1.png)

### Negative Log-Likelihood vs β₁

This visualization shows how the Negative Log-Likelihood changes as β₁ varies.

The optimal β₁ corresponds to the minimum NLL.

![NLL vs Beta1](outputs/nll_vs_beta1.png)

## Optimization

The project performs a numerical search over different values of β₁:

```python
beta1_values = np.linspace(-10, 10, 200)
```

For each value, the model calculates:

* Likelihood
* Negative Log-Likelihood

The optimal values are determined using:

```text
Maximum Likelihood:

β₁* = argmax L(β₁)
```

and:

```text
Minimum Negative Log-Likelihood:

β₁* = argmin NLL(β₁)
```

Since:

```text
NLL = -log(Likelihood)
```

maximizing the Likelihood is mathematically equivalent to minimizing the Negative Log-Likelihood.

## Results

The project demonstrates that the value of β₁ that maximizes the Likelihood corresponds approximately to the value that minimizes the Negative Log-Likelihood.

This confirms the fundamental relationship between Maximum Likelihood Estimation and loss minimization in binary classification and neural network training.


```text
Initial β₁: 2.6

Best β₁ (Maximum Likelihood): 1.5578

Best β₁ (Minimum NLL): 1.5578
```

## Technologies

* Python
* NumPy
* Matplotlib

## Future Improvements

Possible extensions of this project include:

* Implementing Gradient Descent to optimize β₁
* Optimizing all network parameters instead of only β₁
* Adding Binary Cross-Entropy loss
* Comparing Grid Search and Gradient Descent
* Testing different activation functions
* Adding classification accuracy evaluation
* Implementing backpropagation manually
* Extending the model to multiple input features

## Learning Objectives

This project was created to better understand:

* Neural network forward propagation
* ReLU and Sigmoid activation functions
* Binary classification
* Decision boundaries
* Likelihood estimation
* Negative Log-Likelihood
* Parameter optimization
* The relationship between probability and loss functions

## Author

Yasmine
Computer Science Engineering Student | Artificial Intelligence
