import numpy as np
import matplotlib.pyplot as plt

# activation function
def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

x = np.arange(0, 1.01, 0.01)
# data and params
beta0 = np.array([0.3, -1.0, -0.5])
omega0 = np.array([-1.0, 1.8, 0.65])
x_train = [0.09291784,0.46809093,0.93089486,0.67612654,0.73441752,0.86847339,
 0.49873225,0.51083168,0.18343972,0.99380898,0.27840809,0.38028817,
 0.12055708,0.56715537,0.92005746,0.77072270,0.85278176,0.05315950,
 0.87168699,0.58858043]
y_train = [0,1,1,0,0,1,1,0,0,1,0,1,0,1,1,0,1,0, 1,1]

beta1 = 2.6  
# beta1 = 1.5578
omega1 = np.array([-24, -8, 50])

H = np.array([relu(beta0[j] + omega0[j] * x) for j in range(3)])
f = beta1 + np.dot(omega1, H)
p = sigmoid(f)

# Plot f(x)
plt.figure(figsize=(8,5))
plt.plot(x, f, label="f(x)")
plt.axhline(0, color='red', linestyle='--', label="f(x)=0 (decision boundary)")
# Scatter training points colored by class
x_train = np.array(x_train)
y_train = np.array(y_train)
plt.scatter(x_train[y_train==0], [0]*sum(y_train==0), color='blue', label="Class 0", zorder=5)
plt.scatter(x_train[y_train==1], [0]*sum(y_train==1), color='green', label="Class 1", zorder=5)

plt.xlabel("x")
plt.ylabel("f(x)")
plt.title("Function f(x) and its decision boundary")
plt.legend()
plt.grid(True)
plt.show()

plt.plot(x, p)
plt.scatter(x_train, y_train, color='black')
plt.xlabel("x")
plt.ylabel("P(y=1|x)")
plt.title("Sigmoid output with training points")
plt.legend()
plt.grid(True)
plt.show()

# calculating liklihood and NLL
likelihood = 1
Nll =0
for i in range(len(x_train)):
    x_i = x_train[i]
    y_i = y_train[i]

    h = np.array([
        relu(beta0[j] + omega0[j] * x_i)
        for j in range(3)
    ])

    f_i = beta1 + np.dot(omega1, h)
    p_i = sigmoid(f_i)

    likelihood *= (p_i**y_i) * ((1-p_i)**(1-y_i))
    Nll -= y_i*np.log(p_i) + (1-y_i)*np.log(1-p_i)

print("Likelihood (beta1 = 2.6):", likelihood)
print("Negative Log-Likelihood:", Nll)

beta1_values = np.linspace(-10, 10, 200)
likelihoods = []
nlls = []

for b1 in beta1_values:
    L = 1.0
    NLL = 0.0

    for i in range(len(x_train)):
        x_i = x_train[i]
        y_i = y_train[i]

        h = np.array([
            relu(beta0[j] + omega0[j] * x_i)
            for j in range(3)
        ])

        f_i = b1 + np.dot(omega1, h)
        p_i = sigmoid(f_i)

        L *= (p_i**y_i) * ((1 - p_i)**(1 - y_i))
        NLL -= y_i * np.log(p_i) + (1 - y_i) * np.log(1 - p_i)

    likelihoods.append(L)
    nlls.append(NLL)

# --- Find optimal beta1 ---
max_likelihood_idx = np.argmax(likelihoods)
min_nll_idx = np.argmin(nlls)

best_beta1_likelihood = beta1_values[max_likelihood_idx]
best_beta1_nll = beta1_values[min_nll_idx]

print(f"Beta1 that maximizes Likelihood: {best_beta1_likelihood:.4f}")
print(f"Beta1 that minimizes Negative Log-Likelihood: {best_beta1_nll:.4f}")

plt.figure(figsize=(7,4))
plt.plot(beta1_values, likelihoods)
plt.axvline(best_beta1_likelihood, color='red', linestyle='--', 
            label=f'Max L at β₁={best_beta1_likelihood:.2f}')
plt.xlabel("β₁")
plt.ylabel("Likelihood")
plt.title("Likelihood vs β₁")
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(7,4))
plt.plot(beta1_values, nlls)
plt.axvline(best_beta1_nll, color='red', linestyle='--', 
            label=f'Max L at β₁={best_beta1_nll:.2f}')
plt.xlabel("β₁")
plt.ylabel("Negative Log-Likelihood")
plt.title("NLL vs β₁")
plt.legend()
plt.grid(True)
plt.show()
 