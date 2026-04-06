from sklearn.linear_model import LogisticRegression

def run_sklearn_model(X_train, X_test, y_train, y_test):

    # Initialize model
    model = LogisticRegression(max_iter=1000)

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    return y_pred