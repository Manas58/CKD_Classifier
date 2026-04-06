import numpy as np


class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class DecisionTree:
    def __init__(self, max_depth=5, min_samples_split=2, n_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.n_features = n_features

    # ---------- Utility Functions ----------

    def _gini(self, y):
        m = len(y)
        if m == 0:
            return 0

        p1 = np.sum(y == 1) / m
        p0 = np.sum(y == 0) / m
        return 1 - (p1**2 + p0**2)

    def _split(self, X, y, feature, threshold):
        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold

        return X[left_mask], X[right_mask], y[left_mask], y[right_mask]

    def _best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_gini = float("inf")

        n_features = X.shape[1]

        for feature in range(n_features):
            values = np.unique(X[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for threshold in thresholds:
                X_l, X_r, y_l, y_r = self._split(X, y, feature, threshold)

                if len(y_l) == 0 or len(y_r) == 0:
                    continue

                g = (len(y_l)/len(y)) * self._gini(y_l) + \
                    (len(y_r)/len(y)) * self._gini(y_r)

                if g < best_gini:
                    best_gini = g
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _majority_class(self, y):
        values, counts = np.unique(y, return_counts=True)
        return values[np.argmax(counts)]

    # ---------- Tree Builder ----------

    def _build_tree(self, X, y, depth=0):

        # stopping conditions
        if len(set(y)) == 1 or depth >= self.max_depth:
            return Node(value=self._majority_class(y))
        
        if len(y) < self.min_samples_split:
            return Node(value=self._majority_class(y))

        feature, threshold = self._best_split(X, y)

        if feature is None:
            return Node(value=self._majority_class(y))

        X_l, X_r, y_l, y_r = self._split(X, y, feature, threshold)

        left = self._build_tree(X_l, y_l, depth + 1)
        right = self._build_tree(X_r, y_r, depth + 1)

        return Node(feature, threshold, left, right)

    # ---------- Public API ----------

    def fit(self, X, y):
        if not isinstance(X, np.ndarray):
            X = X.values
        if not isinstance(y, np.ndarray):
            y = y.values

        self.tree = self._build_tree(X, y)

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        else:
            return self._predict_one(x, node.right)

    def predict(self, X):
        if not isinstance(X, np.ndarray):
            X = X.values

        return np.array([self._predict_one(x, self.tree) for x in X])