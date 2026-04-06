import numpy as np
from models.decision_tree.myModel import DecisionTree


class RandomForest:
    def __init__(self, n_trees=10, max_depth=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = [] #output of all n trees will be stored here

    def _bootstrap_sample(self, X, y): #function to create random samples of data for each tree
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X, y):
        if not isinstance(X, np.ndarray):
            X = X.values
        if not isinstance(y, np.ndarray):
            y = y.values

        self.trees = []

        for _ in range(self.n_trees):
            n_features = int(np.sqrt(X.shape[1]))
            tree = DecisionTree(
                max_depth=self.max_depth,
                n_features=n_features
            )

            X_sample, y_sample = self._bootstrap_sample(X, y)
            tree.fit(X_sample, y_sample)

            self.trees.append(tree)

    def predict(self, X):
        if not isinstance(X, np.ndarray):
            X = X.values

        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        final_preds = []

        for i in range(X.shape[0]):
            values, counts = np.unique(tree_preds[:, i], return_counts=True)
            final_preds.append(values[np.argmax(counts)])

        return np.array(final_preds)