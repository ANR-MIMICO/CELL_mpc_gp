import torch
import numpy as np

from sgp_cell.common.covariance import mahalanobis2
from torch import LongTensor, Tensor
from collections import deque
from scipy.stats import chi2
from sgp_cell.agents import Agent
from sgp_cell.common.pca import pca, project, reconstruct


class SGPOnlineTrainer:
    def __init__(
        self,
        in_dim,
        out_dim,
        agent_cls,
        agent_kwargs,
        neighbor_confidence=0.95,
        min_points=3,
        reconstruct_threshold=0.2,
        confidence_forget=0.2,
        confidence_norm_steepness=2,
        confidence_destroy_th=0.1,
        kernel_lengthscale=1.0,
        jitter=1e-8,
    ):
        self.in_dim, self.out_dim = in_dim, out_dim
        self.agent_cls = agent_cls
        self.agent_kwargs = agent_kwargs
        self.min_points = min_points
        self.confidence_forget_lmbd = confidence_forget
        self.confidence_norm_steepness = confidence_norm_steepness
        self.confidence_destroy_threshold = confidence_destroy_th
        self.neighbor_confidence = neighbor_confidence
        self.mahalanobis_neighbor_confidence = torch.as_tensor(
            chi2.ppf(neighbor_confidence, df=self.in_dim)
        )
        self.buffer = deque([], maxlen=min_points)
        self.agents: list[Agent] = []
        self.jitter = jitter
        self.l = kernel_lengthscale

        self.k_closest = 4
        self.reconstruct_threshold = reconstruct_threshold
        self.cov = torch.empty((0, self.in_dim, self.in_dim), dtype=torch.float32)
        self.mean = torch.empty((0, self.in_dim), dtype=torch.float32)
        self.confidence = torch.empty((0, 1))

    @property
    def n_agents(self):
        return len(self.agents)

    @property
    def buffer_data(self):
        X, y = map(torch.vstack, zip(*self.buffer))
        return X.double(), y.double()

    def snapshot(self):
        return {
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "n_retained": [a.current_mem_size for a in self.agents],
            "cov": self.cov.cpu().numpy(),
            "mean": self.mean.cpu().numpy(),
            "confidence": self.confidence.cpu().numpy(),
            "retained_points": [
                (a.X_train.cpu().numpy(), a.y_train.cpu().numpy()) for a in self.agents
            ],
        }

    def reset(self):
        self.buffer.clear()

    def destroy_agent(self, agent_idxs: LongTensor):
        mask = ~torch.isin(torch.arange(self.n_agents), agent_idxs)
        self.cov = self.cov[mask]
        self.mean = self.mean[mask]
        self.confidence = self.confidence[mask]
        self.agents = [a for id, a in enumerate(self.agents) if id not in agent_idxs]

    def create_agent(self, ini_X: Tensor, ini_y: Tensor):
        new_agent = self.agent_cls(
            ini_X,
            ini_y,
            **self.agent_kwargs,
        )
        self.confidence = torch.vstack(
            [
                self.confidence,
                torch.zeros((1, 1)),
            ]
        )
        mean, cov = new_agent.spatialization(eps=self.jitter)
        # for standardization
        self.cov = torch.vstack(
            [
                self.cov,
                cov.view(1, self.in_dim, self.in_dim),
            ]
        )
        self.mean = torch.vstack(
            [
                self.mean,
                mean.view(1, self.in_dim),
            ]
        )

        self.agents.append(new_agent)
        self.buffer.clear()

    def distances(self, x_new, agents_idxs=slice(None)):
        means = self.mean[agents_idxs]  # (n_agents, n_features)
        covs = self.cov[agents_idxs]  # (n_agents, n_features, n_features)
        P = torch.linalg.inv(covs)  # (n_agents, n_features, n_features)
        dm2 = torch.vmap(mahalanobis2, in_dims=(None, 0, 0))(
            x_new, P, means
        )  # (n_agents, 1)
        return dm2

    def _activations(self, x_new: Tensor):
        distances = self.distances(x_new.view(-1)).view(self.n_agents)
        activations = torch.exp(-0.5 * distances / (self.l**2)).view(-1, 1)
        return activations

    def learn_one(self, x_new: Tensor, y_new: Tensor):
        if self.n_agents == 0 and (len(self.buffer) >= self.min_points):
            self.create_agent(*self.buffer_data)
            return dict(
                n_agents=self.n_agents,
                n_neighbors=0,
                n_updated=1,
                n_created=1,
                point_ingested=False,
                min_mahalanobis_dist=np.nan,
                neighbors=[],
                agents_selected=[],
            )
        elif self.n_agents == 0:
            self.buffer.append((x_new, y_new))
            return dict(
                n_agents=self.n_agents,
                n_neighbors=0,
                n_updated=0,
                n_created=0,
                point_ingested=False,
                min_mahalanobis_dist=np.nan,
                neighbors=[],
                agents_selected=[],
            )

        # check neighbors
        distances = self.distances(x_new.view(-1))
        neighbors_mask = (distances <= self.mahalanobis_neighbor_confidence).view(
            self.n_agents
        )
        neighbors = torch.where(neighbors_mask)[0]
        n_neighbors = len(neighbors)
        closest = torch.argmin(distances)

        if n_neighbors == 0:
            agents_to_update = [closest]
        else:
            agents_to_update = neighbors.clone()

        if len(agents_to_update) > 0:
            agents_to_update = [
                agents_to_update[torch.argmin(distances[agents_to_update])]
            ]
        # update agents
        point_has_been_ingested = False
        for id in agents_to_update:
            swapped = self.agents[id].learn_one(x_new, y_new)
            point_has_been_ingested |= swapped

            if swapped:
                self.mean[id], self.cov[id] = self.agents[id].spatialization(
                    eps=self.jitter
                )

        # update confidence for single neighbor
        if n_neighbors == 1:
            closest_values, closest_agents = torch.topk(
                distances.view(-1), k=min(self.k_closest, self.n_agents), largest=False
            )
            if not torch.isin(neighbors, closest_agents):
                closest_agents = torch.cat((neighbors, closest_agents)).view(-1, 1)
                closest_values = distances[closest_agents]

            closest_mus, _ = self._predict_one(x_new, closest_agents)
            activations = torch.exp(-0.5 * closest_values / (self.l**2)).view(-1, 1)
            total_activation = torch.sum(activations) + 1e-12
            weights = activations / total_activation
            w_mu = torch.sum(closest_mus * weights, dim=0)
            E = torch.abs(y_new - w_mu).mean()  # (out_dim,) -> baseline error

            mask = (
                torch.arange(len(closest_agents))
                != torch.where(closest_agents == neighbors[0])[0]
            )
            total_activation_mi = torch.sum(activations[mask]) + 1e-12
            weights_mi = activations[mask] / total_activation_mi
            w_mu_mi = torch.sum(closest_mus[mask] * weights_mi, dim=0)
            Emi = [torch.abs(y_new.view(-1) - w_mu_mi).mean()]
            Emi = torch.stack(Emi)  # (n_neighbors,)
            Ci = torch.tanh(self.confidence_norm_steepness * ((Emi - E) / E))

            # update confidence
            lmb = self.confidence_forget_lmbd
            self.confidence[neighbors] = (
                self.confidence[neighbors] * (1 - lmb) + lmb * Ci.view(-1, 1)
            ).float()

            # destroy too bad agents
            agents_to_destroy = neighbors[
                (
                    self.confidence[neighbors] < -self.confidence_destroy_threshold
                ).squeeze()
            ]
            self.destroy_agent(agents_to_destroy)

        # update confidence for multiple neighbors
        if n_neighbors > 1:
            n_mus, _ = self._predict_one(x_new, neighbors)
            activations = torch.exp(-0.5 * distances[neighbors] / (self.l**2)).view(
                -1, 1
            )

            # weighted mean
            total_activation = torch.sum(activations) + 1e-12
            weights = activations / total_activation
            w_mu = torch.sum(n_mus * weights, dim=0)
            E = torch.abs(y_new - w_mu).mean()  # (out_dim,)

            Emi = []
            for i in range(n_neighbors):
                mask = torch.arange(n_neighbors) != i
                total_activation_mi = torch.sum(activations[mask]) + 1e-12
                weights_mi = activations[mask] / total_activation_mi
                w_mu_mi = torch.sum(n_mus[mask] * weights_mi, dim=0)
                Emi += [torch.abs(y_new.view(-1) - w_mu_mi).mean()]

            Emi = torch.stack(Emi)  # (n_neighbors,)
            Ci = torch.tanh(self.confidence_norm_steepness * ((Emi - E) / E))
            # update confidence
            lmb = self.confidence_forget_lmbd
            self.confidence[neighbors] = (
                self.confidence[neighbors] * (1 - lmb) + lmb * Ci.view(-1, 1)
            ).float()

            # destroy too bad agents
            agents_to_destroy = neighbors[
                (
                    self.confidence[neighbors] < -self.confidence_destroy_threshold
                ).squeeze()
            ]
            self.destroy_agent(agents_to_destroy)

        if (
            (not point_has_been_ingested)
            and (n_neighbors == 0)
            and (len(self.buffer) >= self.min_points)
        ):
            self.create_agent(*self.buffer_data)
        if n_neighbors == 0 and (not point_has_been_ingested):
            self.buffer.append((x_new, y_new))

        return dict(
            n_agents=self.n_agents,
            n_neighbors=n_neighbors,
            n_updated=len(agents_to_update),
            n_created=int((not point_has_been_ingested) and (len(neighbors) == 0)),
            point_ingested=point_has_been_ingested,
            min_mahalanobis_dist=distances.min().numpy(),
            neighbors=neighbors.numpy(),
            agents_selected=np.array(agents_to_update),
        )

    def _predict_one(self, x: Tensor, agents_idxs: LongTensor):
        mus, vars = [], []
        for agent_id in agents_idxs.view(-1):
            mu, var = self.agents[agent_id.item()].predict(x)
            mus += [mu]
            vars += [var]
        mus = torch.vstack(mus)
        vars = torch.vstack(vars)
        return mus, vars

    def predict_one(self, x: Tensor, k=4):
        # check k closest
        distances = self.distances(x.view(-1))
        neighbors_mask = (distances <= self.mahalanobis_neighbor_confidence).view(
            self.n_agents
        )
        neighbors = torch.where(neighbors_mask)[0]
        n_neighbors = len(neighbors)

        if n_neighbors == 0:
            closest_values, neighbors = torch.topk(
                distances.view(-1), k=min(k, self.n_agents), largest=False
            )
        mus, vars = self._predict_one(x, neighbors)

        # check for most confident agent
        most_confident_idx = torch.argmin(vars.mean(dim=1))
        return mus[most_confident_idx], vars[most_confident_idx]
