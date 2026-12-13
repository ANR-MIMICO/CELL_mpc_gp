import torch
import numpy as np
import json
from torch import Tensor
from scipy.linalg import solve_triangular
from smt.surrogate_models import GPX
from typing import List
from sgp_cell.common.objectives import compute_aic
from sklearn.preprocessing import StandardScaler


def get_inverse_cov_from_smtgpx(model: GPX):
    d = json.loads(model._gpx.__repr__())
    r_chol = d["experts"][0]["inner_params"]["r_chol"]
    dims = r_chol["dim"]
    r_chol = np.array(r_chol["data"]).reshape(*dims)

    K = r_chol @ r_chol.T
    Km1 = np.linalg.inv(K)
    return K, Km1


class MultiOutputSmtAgent:
    model: GPX

    def __init__(
        self,
        ini_X: Tensor,
        ini_y: Tensor,
        model_kwargs: dict,
        param_coeff=0.1,
        standardize=False,
        substitution_heuristic="random",
    ):
        ini_X, ini_y = torch.atleast_2d(ini_X), torch.atleast_2d(ini_y)
        self.standardize = standardize

        assert substitution_heuristic in [
            "random",
            "inv_influence",
        ]
        self.substitution_heuristic = substitution_heuristic

        self.in_dim, self.out_dim = ini_X.size(-1), ini_y.size(-1)
        self.X_train = ini_X.clone()
        self.y_train = ini_y.clone()
        self.model_kwargs = model_kwargs
        self.param_coef = param_coeff

        self.model = self.build_model(self.X_train, self.y_train)

    @property
    def current_mem_size(self):
        return self.X_train.size(0)

    def build_model(self, X_train: Tensor, y_train: Tensor) -> List[GPX]:
        X_train = X_train.numpy()
        y_train = y_train.numpy()
        models = []
        scalings = []
        for i in range(self.out_dim):
            feature_scaler = StandardScaler()
            feature_scaler.fit(X_train)
            target_scaler = StandardScaler()
            target_scaler.fit(y_train[:, i].reshape(-1, 1))
            var_scaler = StandardScaler(with_mean=False)
            var_scaler.fit(y_train[:, i].reshape(-1, 1))
            scalings += [(feature_scaler, target_scaler, var_scaler)]

            # models
            sm = GPX(print_global=False, **self.model_kwargs)
            if not self.standardize:
                sm.set_training_values(X_train, y_train[:, i])
            else:
                sm.set_training_values(
                    feature_scaler.transform(X_train),
                    target_scaler.transform(y_train[:, i].reshape(-1, 1)),
                )
            sm.train()
            models += [sm]
        return models, scalings

    def _predict(
        self, models: tuple[List[GPX], List[StandardScaler]], X_test: np.ndarray
    ):
        pred_values, pred_variances = [], []
        for m, (feature_scaler, target_scaler, var_scaler) in zip(*models):
            if self.standardize:
                X_z = feature_scaler.transform(X_test)
                y_pred = target_scaler.inverse_transform(
                    m.predict_values(X_z).reshape(-1, 1)
                )
                y_pred_var = var_scaler.inverse_transform(
                    m.predict_variances(X_z).reshape(-1, 1)
                )
            else:
                y_pred = m.predict_values(X_test)
                y_pred_var = m.predict_variances(X_test).reshape(-1, 1)
            pred_values += [y_pred]
            pred_variances += [y_pred_var]
        return np.stack(pred_values, axis=1), np.stack(pred_variances, axis=1)

    def predict(self, X_test: Tensor):
        X_test = X_test.numpy().astype(np.float64)
        posterior_mean, posterior_variance = self._predict(self.model, X_test)
        posterior_mean = torch.as_tensor(posterior_mean)
        posterior_variance = torch.as_tensor(posterior_variance)
        return posterior_mean.reshape(-1, self.out_dim), posterior_variance.reshape(
            -1, self.out_dim
        )

    def spatialization(self, eps=1e-6):
        return (
            torch.mean(self.X_train, dim=0),
            torch.cov(self.X_train.T).view(self.in_dim, self.in_dim)
            + torch.eye(self.in_dim, self.in_dim) * eps,
        )

    def swap_points(self, x_new: Tensor, y_new: Tensor, swap_id):
        swap_mask = torch.ones(self.current_mem_size + 1, dtype=torch.bool)
        swap_mask[swap_id] = False
        self.X_train = torch.vstack((self.X_train, x_new))[swap_mask]
        self.y_train = torch.vstack((self.y_train, y_new))[swap_mask]

    def add_point(self, x_new: Tensor, y_new: Tensor):
        self.X_train = torch.vstack((self.X_train, x_new.view(1, self.in_dim)))
        self.y_train = torch.vstack((self.y_train, y_new.view(1, self.out_dim)))

    def _likelihoods(self, models: List[GPX]):
        return np.stack([m._gpx.likelihoods() for m in models])

    def loss(self, model: tuple[List[GPX], List[StandardScaler]], X: Tensor, y: Tensor):
        log_likelihood = np.log(self._likelihoods(model[0])).mean()
        l = compute_aic(X.size(0), log_likelihood, alpha=self.param_coef)
        return l

    def learn_one(self, x_new: Tensor, y_new: Tensor) -> bool:
        d = self.current_mem_size
        X_z, y_z = self.X_train.clone(), self.y_train.clone()  # current configuration
        X_full = torch.vstack((X_z, x_new))
        y_full = torch.vstack((y_z, y_new))

        nominal_loss = self.loss(self.model, X_z, y_z)

        add_model = self.build_model(X_full, y_full)
        add_loss = self.loss(add_model, X_full, y_full)

        if self.substitution_heuristic == "random":
            swap_candidate_id = np.random.randint(0, d)
        elif self.substitution_heuristic == "inv_influence":
            influence = np.sum(
                [np.diag(get_inverse_cov_from_smtgpx(m)[1]) for m in self.model[0]],
                axis=0,
            )
            swap_candidate_id = np.argmin(influence)

        swap_mask = torch.ones(d + 1, dtype=torch.bool)
        swap_mask[swap_candidate_id] = False
        swap_model = self.build_model(X_full[swap_mask], y_full[swap_mask])
        swap_loss = self.loss(swap_model, X_full[swap_mask], y_full[swap_mask])

        we_could_swap = swap_loss < nominal_loss
        we_could_add = add_loss < nominal_loss
        if we_could_swap and (not we_could_add):
            self.swap_points(x_new, y_new, swap_candidate_id)
            self.model = swap_model
            return True
        if we_could_add and (not we_could_swap):
            self.add_point(x_new, y_new)
            self.model = add_model
            return True
        if we_could_add and we_could_swap:
            we_should_swap = swap_loss < add_loss
            if we_should_swap:
                self.swap_points(x_new, y_new, swap_candidate_id)
                self.model = swap_model
            else:
                self.add_point(x_new, y_new)
                self.model = add_model
            return True
        return False
