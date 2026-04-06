# Workflow: 
    # 1. Sigmoid function
    # 2. Initialize parameters
    # 3. Compute cost (log loss)
    # 4. Gradient descent
    # 5. Train function
    # 6. Predict function


def sigmoid(z):
    import numpy as np
    return 1 / (1 + np.exp(-z))


def initialize_params(n_features):
    import numpy as np
    w = np.zeros(n_features)
    b = 0
    return w, b


def compute_cost(y, y_pred):
    import numpy as np
    m = len(y)

#log loss 
    #Adding a small constant (1e-9) to prevent log(0)
    cost = -(1/m) * np.sum(
        y * np.log(y_pred + 1e-9) + 
        (1 - y) * np.log(1 - y_pred + 1e-9)
    )
    
    return cost


def gradient_descent(X, y, w, b, lr):
    import numpy as np
    m = X.shape[0]

    y_pred = sigmoid(np.dot(X, w) + b)

    dw = (1/m) * np.dot(X.T, (y_pred - y))
    db = (1/m) * np.sum(y_pred - y)

    w -= lr * dw
    b -= lr * db

    return w, b


# We use prev_cost to track the cost from the previous epoch and compare it with the current cost. If the absolute difference between them is less than a specified tolerance (tol), we stop training early, as it indicates that the model has converged and further training may not yield significant improvements.

#1e-5 because it is a common choice for a small tolerance value that indicates convergence. It allows the model to stop training when the cost function changes very little between iterations, suggesting that the model has reached a minimum or is close to it. This helps prevent overfitting and saves computational resources by avoiding unnecessary training epochs once the model has effectively learned from the data.
import numpy as np
#lr 0.1 gives better ressults than 0.01 because it allows the model to converge faster. A smaller learning rate like 0.01 may require more epochs to reach the optimal parameters, while 0.1 can help the model find a good solution more quickly. However, it's important to monitor the cost during training, as a learning rate that is too high can cause the cost to diverge or oscillate.
def train(X, y, lr=0.1, epochs=2000, tol=1e-5):

    w, b = initialize_params(X.shape[1])
    costs = []
    prev_cost = float('inf')

    for i in range(epochs):
        y_pred = sigmoid(np.dot(X, w) + b)

        cost = compute_cost(y, y_pred)
        costs.append(cost)

        # Early stopping condition
        if abs(prev_cost - cost) < tol:
            print(f"Stopped early at epoch {i}")
            break

        prev_cost = cost

        w, b = gradient_descent(X, y, w, b, lr)

        if i % 100 == 0:
            print(f"Epoch {i}, Cost: {cost}")

    return w, b, costs


def predict(X, w, b):
    import numpy as np

    y_pred = sigmoid(np.dot(X, w) + b)

    # Convert probabilities to binary predictions (0 / 1)
    return (y_pred >= 0.5).astype(int)