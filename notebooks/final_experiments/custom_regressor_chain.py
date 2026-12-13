import numpy as np
from river import compose

def as_dict(x):
    return {i: xi for i, xi in enumerate(x)}

def as_vector(x: dict):
    return np.array(list(x.values()))

class CustomRegressorChain:
    def __init__(self, cls, kwargs):
        self.regressors = []
        self.cls = cls
        self.kwargs = kwargs

    @property
    def initialized(self):
        return len(self.regressors) > 0

    def predict_one(self, x):
        if not self.initialized:
            return {}
        y_pred = {}
        for idx, regressor in enumerate(self.regressors):
            y_pred[idx] = regressor.predict_one(x)
        return y_pred

    def learn_one(self, x_new, y_new: dict):
        if not self.initialized:
            n_output = len(y_new)
            self.regressors = [compose.FuncTransformer(as_dict) | self.cls(**self.kwargs) for i in range(n_output)]
        for regressor, k in zip(self.regressors, y_new):
            regressor.learn_one(x_new, y_new[k])