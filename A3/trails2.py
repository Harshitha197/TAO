import numpy as np
import matplotlib.pyplot as plt

# Function to compute numerical gradient (using central difference)
def numerical_gradient(f, x, y, h):
    df_dx = (f(x + h, y) - f(x - h, y)) / (2 * h)
    df_dy = (f(x, y + h) - f(x, y - h)) / (2 * h)
    return df_dx, df_dy

# Define the functions
def f1(x, y):
    return x**2 + y**2

def f2(x, y):
    return np.sin(x) + np.cos(y)

def f3(x, y):
    return np.exp(x * y)

# Analytical gradient functions
def grad_f1(x, y):
    return 2*x, 2*y

def grad_f2(x, y):
    return np.cos(x), -np.sin(y)

def grad_f3(x, y):
    return y * np.exp(x * y), x * np.exp(x * y)

# Generate a grid for plotting
x_vals = np.linspace(-2, 2, 400)
y_vals = np.linspace(-2, 2, 400)
X, Y = np.meshgrid(x_vals, y_vals)

# Plot level curves and gradients
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

functions = [f1, f2, f3]
grad_functions = [grad_f1, grad_f2, grad_f3]
titles = [r"$f(x, y) = x^2 + y^2$", r"$f(x, y) = \sin(x) + \cos(y)$", r"$f(x, y) = \exp(x \cdot y)$"]

for i, (f, grad_f, title) in enumerate(zip(functions, grad_functions, titles)):
    Z = f(X, Y)
    axs[i].contour(X, Y, Z, levels=20)
    axs[i].set_title(title)
    axs[i].set_xlabel('x')
    axs[i].set_ylabel('y')
    
    # Add gradient quiver plot
    X_quiver, Y_quiver = np.meshgrid(np.linspace(-2, 2, 20), np.linspace(-2, 2, 20))
    U, V = grad_f(X_quiver, Y_quiver)
    axs[i].quiver(X_quiver, Y_quiver, U, V, color='r', alpha=0.6)

plt.tight_layout()
plt.show()

# Compute and compare gradients at a point (x, y)
x0, y0 = 1.0, 1.0
h = 1e-5  # Smaller step size for numerical gradient

for i, (f, grad_f, title) in enumerate(zip(functions, grad_functions, titles)):
    grad_analytical = grad_f(x0, y0)
    grad_numerical = numerical_gradient(f, x0, y0, h)
    
    print(f"\n{title}")
    print("  Analytical:", grad_analytical)
    print("  Numerical: ", grad_numerical)
    error = np.linalg.norm(np.array(grad_analytical) - np.array(grad_numerical))
    print(f"  Error:      {error:.2e}")