import numpy as np
import matplotlib.pyplot as plt

# Function to compute numerical derivative
def numerical_derivative(f, x, h):
    return (f(x + h) - f(x)) / h

# (i) f(x) = 1/x, x ∈ [0.1, 0.2]
x1 = np.linspace(0.1, 0.2, 500)
h1 = x1[1] - x1[0]  # Spacing between consecutive points

# Analytical derivative for f(x) = 1/x
analytical_derivative_1 = -1 / x1**2

# Numerical derivative for f(x) = 1/x
f1 = lambda x: 1 / x
numerical_derivative_1 = numerical_derivative(f1, x1, h1)

# (ii) f(x) = x * sin(x), x ∈ [-π, π]
x2 = np.linspace(-np.pi, np.pi, 1000)
h2 = x2[1] - x2[0]  # Spacing between consecutive points

# Analytical derivative for f(x) = x * sin(x)
analytical_derivative_2 = np.sin(x2) + x2 * np.cos(x2)

# Numerical derivative for f(x) = x * sin(x)
f2 = lambda x: x * np.sin(x)
numerical_derivative_2 = numerical_derivative(f2, x2, h2)

# Plotting results for both functions
fig, axs = plt.subplots(2, 1, figsize=(10, 8))

# Plot for f(x) = 1/x
axs[0].plot(x1, analytical_derivative_1, label="Analytical Derivative", color='blue')
axs[0].plot(x1, numerical_derivative_1, label="Numerical Derivative", color='red', linestyle='dashed')
axs[0].set_title(r"Derivative of $f(x) = 1/x$ on $[0.1, 0.2]$")
axs[0].legend()
axs[0].set_xlabel('x')
axs[0].set_ylabel("df/dx")

# Plot for f(x) = x * sin(x)
axs[1].plot(x2, analytical_derivative_2, label="Analytical Derivative", color='blue')
axs[1].plot(x2, numerical_derivative_2, label="Numerical Derivative", color='red', linestyle='dashed')
axs[1].set_title(r"Derivative of $f(x) = x \sin(x)$ on $[-\pi, \pi]$")
axs[1].legend()
axs[1].set_xlabel('x')
axs[1].set_ylabel("df/dx")

plt.tight_layout()
plt.show()
