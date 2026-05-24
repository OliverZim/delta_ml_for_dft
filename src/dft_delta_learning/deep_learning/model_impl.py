"""Deep learning model implementations and training functions.

Provides ``nn.Module`` classes for SchNet (3D geometry), GCN (2D graph),
and GINE (2D graph + edge features), along with training and prediction
utilities.
"""

from __future__ import annotations

import copy
from typing import Any, TypeVar

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINEConv, global_add_pool
from torch_geometric.nn.models import SchNet
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Shared constants and utilities
# ---------------------------------------------------------------------------


def normalize_target(
    y: np.ndarray, train_indices: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Z-score normalize target values using training-set statistics.

    Args:
        y: Full target array (flattened, shape ``(N,)``).
        train_indices: Integer indices of training samples.

    Returns:
        Tuple of ``(y_normalized, mean, std)``.
        If ``std == 0`` it is clamped to 1 to avoid division by zero.
    """
    mean = float(y[train_indices].mean())
    std = float(y[train_indices].std())
    if std == 0.0:
        std = 1.0
    y_norm = (y - mean) / std
    return y_norm, mean, std


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute evaluation metrics (MAE, RMSE, R², Pearson r).

    Args:
        y_true: Ground-truth values (flattened).
        y_pred: Predicted values (flattened).

    Returns:
        Dict with keys ``mae_ev``, ``rmse_ev``, ``r2``, ``pearson_r``.
    """
    return {
        "mae_ev": float(mean_absolute_error(y_true, y_pred)),
        "rmse_ev": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(pearsonr(np.ravel(y_true), np.ravel(y_pred))[0]),
    }


# ---------------------------------------------------------------------------
# Model classes
# ---------------------------------------------------------------------------


class SchNetModule(nn.Module):
    """SchNet model for 3D geometry-based molecular property prediction.

    Wraps ``torch_geometric.nn.models.SchNet`` for scalar regression.
    Takes atomic numbers and 3D positions as input — no featurisation
    beyond the geometry itself is needed.
    """

    def __init__(
        self,
        hidden_channels: int = 128,
        num_filters: int = 128,
        num_interactions: int = 6,
        num_gaussians: int = 50,
        cutoff: float = 5.0,
        max_num_neighbors: int = 32,
        use_baseline_as_input: bool = False,
    ) -> None:
        super().__init__()
        self.use_baseline_as_input = use_baseline_as_input
        self.schnet = SchNet(
            hidden_channels=hidden_channels,
            num_filters=num_filters,
            num_interactions=num_interactions,
            num_gaussians=num_gaussians,
            cutoff=cutoff,
            max_num_neighbors=max_num_neighbors,
        )
        if use_baseline_as_input:
            self.baseline_head = nn.Linear(2, 1)

    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass.

        Args:
            data: PyG ``Data`` object with attributes ``z``, ``pos``,
                ``batch``, and optionally ``y_baseline`` when
                ``use_baseline_as_input`` is enabled.

        Returns:
            Predictions of shape ``(batch_size,)``.
        """
        x = self.schnet(data.z, data.pos, data.batch)  # (batch_size, 1)
        if self.use_baseline_as_input:
            baseline = data.y_baseline  # shape (batch_size, 1) or (batch_size,)
            if baseline.dim() == 1:
                baseline = baseline.unsqueeze(-1)
            x = torch.cat([x, baseline], dim=1)
            x = self.baseline_head(x)
        return x.squeeze(-1)


class GCNRegressor(nn.Module):
    """Graph Convolutional Network for molecular property regression.

    Uses stacked ``GCNConv`` layers with ReLU activations and dropout,
    followed by global add pooling and a 2-layer MLP head.
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_baseline_as_input: bool = False,
    ) -> None:
        super().__init__()
        self.use_baseline_as_input = use_baseline_as_input
        self.input_proj = nn.Linear(input_dim, hidden_channels)
        self.convs = nn.ModuleList(
            [GCNConv(hidden_channels, hidden_channels) for _ in range(num_layers)]
        )
        head_input_dim = (
            hidden_channels + 1 if use_baseline_as_input else hidden_channels
        )
        self.head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.dropout = dropout

    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass.

        Args:
            data: PyG ``Data`` object with ``x``, ``edge_index``, ``batch``,
                and optionally ``y_baseline`` when
                ``use_baseline_as_input`` is enabled.

        Returns:
            Predictions of shape ``(batch_size,)``.
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.input_proj(x)
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_add_pool(x, batch)
        if self.use_baseline_as_input:
            y_b = data.y_baseline  # shape (batch_size, 1)
            x = torch.cat([x, y_b], dim=1)  # (batch_size, hidden_channels + 1)
        return self.head(x).squeeze(-1)


class GINERegressor(nn.Module):
    """Graph Isomorphism Network with Edge features for regression.

    Uses stacked ``GINEConv`` layers (each wrapping a 2-layer MLP),
    an edge-attribute encoder, and the same MLP head as ``GCNRegressor``.
    """

    def __init__(
        self,
        input_dim: int = 8,
        hidden_channels: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        edge_dim: int = 8,
        use_baseline_as_input: bool = False,
    ) -> None:
        super().__init__()
        self.use_baseline_as_input = use_baseline_as_input
        self.input_proj = nn.Linear(input_dim, hidden_channels)
        self.edge_encoder = nn.Linear(edge_dim, hidden_channels)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINEConv(mlp))

        head_input_dim = (
            hidden_channels + 1 if use_baseline_as_input else hidden_channels
        )
        self.head = nn.Sequential(
            nn.Linear(head_input_dim, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )
        self.dropout = dropout

    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass.

        Args:
            data: PyG ``Data`` object with ``x``, ``edge_index``,
                ``edge_attr``, ``batch``, and optionally ``y_baseline``
                when ``use_baseline_as_input`` is enabled.

        Returns:
            Predictions of shape ``(batch_size,)``.
        """
        x, edge_index, edge_attr, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )
        x = self.input_proj(x)
        edge_attr = self.edge_encoder(edge_attr)
        for conv in self.convs:
            x = conv(x, edge_index, edge_attr)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_add_pool(x, batch)
        if self.use_baseline_as_input:
            y_b = data.y_baseline  # shape (batch_size, 1)
            x = torch.cat([x, y_b], dim=1)  # (batch_size, hidden_channels + 1)
        return self.head(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def _evaluate_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device | str,
) -> tuple[float, float, float]:
    """Compute loss and MAE on a DataLoader (no gradient tracking)."""
    model.eval()
    total_loss = 0.0
    total_graphs = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds = model(batch)
            loss = F.mse_loss(preds, batch.y.view(-1))
            total_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch.y.cpu().numpy().ravel())

    avg_loss = total_loss / total_graphs
    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return avg_loss, mae, rmse


_M = TypeVar("_M", bound=nn.Module)


def _train_loop(
    model: _M,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device | str,
    max_epochs: int,
    patience: int,
) -> tuple[_M, dict[str, float], list[dict[str, float]]]:
    """Generic training loop with early stopping on validation MAE."""
    best_val_mae = float("inf")
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0
    history: list[dict[str, float]] = []
    pbar = tqdm(range(1, max_epochs + 1), desc="Training", unit="epoch")

    for epoch in pbar:
        # -- Training phase ---------------------------------------------------
        model.train()
        train_loss = 0.0
        total_graphs = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch)
            loss = F.mse_loss(preds, batch.y.view(-1))
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.num_graphs
            total_graphs += batch.num_graphs

        avg_train_loss = train_loss / total_graphs

        # -- Validation phase -------------------------------------------------
        val_loss, val_mae, val_rmse = _evaluate_on_loader(model, val_loader, device)

        history.append(
            {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "val_loss": val_loss,
                "val_mae_ev": val_mae,
                "val_rmse_ev": val_rmse,
            }
        )

        # -- Early stopping ---------------------------------------------------
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # Update progress bar
        pbar.set_postfix(
            train_loss=f"{avg_train_loss:.4f}",
            val_mae=f"{val_mae:.4f}",
            best_mae=f"{best_val_mae:.4f}",
            patience=f"{epochs_no_improve}/{patience}",
        )

        if epochs_no_improve >= patience:
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = {"best_val_mae_ev": best_val_mae}
    return model, metrics, history


# ---------------------------------------------------------------------------
# Public training functions
# ---------------------------------------------------------------------------


def train_schnet(
    config: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device | str,
) -> tuple[SchNetModule, dict[str, float], list[dict[str, float]]]:
    """Train a SchNet model with early stopping.

    Args:
        config: Object with attributes ``hidden_channels``, ``num_filters``,
            ``num_interactions``, ``num_gaussians``, ``cutoff``,
            ``max_num_neighbors``, ``lr``, ``max_epochs``, ``patience``.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: ``torch.device`` or string (``"cpu"``, ``"cuda"``, …).

    Returns:
        Tuple of ``(best_model, metrics, history)``.
    """
    model = SchNetModule(
        hidden_channels=config.hidden_channels,
        num_filters=config.num_filters,
        num_interactions=config.num_interactions,
        num_gaussians=config.num_gaussians,
        cutoff=config.cutoff,
        max_num_neighbors=config.max_num_neighbors,
        use_baseline_as_input=getattr(config, "use_baseline_as_input", False),
    ).to(device)

    optimizer = Adam(model.parameters(), lr=config.lr)

    return _train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        max_epochs=config.max_epochs,
        patience=config.patience,
    )


def train_gcn(
    config: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device | str,
) -> tuple[GCNRegressor, dict[str, float], list[dict[str, float]]]:
    """Train a GCN regression model with early stopping.

    Args:
        config: Object with attributes ``input_dim``, ``hidden_channels``,
            ``num_layers``, ``dropout``, ``lr``, ``max_epochs``, ``patience``.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: ``torch.device`` or string.

    Returns:
        Tuple of ``(best_model, metrics, history)``.
    """
    model = GCNRegressor(
        input_dim=getattr(config, "input_dim", 8),
        hidden_channels=config.hidden_channels,
        num_layers=config.num_layers,
        dropout=getattr(config, "dropout", 0.1),
        use_baseline_as_input=getattr(config, "use_baseline_as_input", False),
    ).to(device)

    optimizer = Adam(model.parameters(), lr=config.lr)

    return _train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        max_epochs=config.max_epochs,
        patience=config.patience,
    )


def train_gine(
    config: Any,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device | str,
) -> tuple[GINERegressor, dict[str, float], list[dict[str, float]]]:
    """Train a GINE regression model with early stopping.

    Args:
        config: Object with attributes ``input_dim``, ``hidden_channels``,
            ``num_layers``, ``dropout``, ``edge_dim``, ``lr``,
            ``max_epochs``, ``patience``.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: ``torch.device`` or string.

    Returns:
        Tuple of ``(best_model, metrics, history)``.
    """
    model = GINERegressor(
        input_dim=getattr(config, "input_dim", 8),
        hidden_channels=config.hidden_channels,
        num_layers=config.num_layers,
        dropout=getattr(config, "dropout", 0.1),
        edge_dim=getattr(config, "edge_dim", 8),
        use_baseline_as_input=getattr(config, "use_baseline_as_input", False),
    ).to(device)

    optimizer = Adam(model.parameters(), lr=config.lr)

    return _train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        max_epochs=config.max_epochs,
        patience=config.patience,
    )


# ---------------------------------------------------------------------------
# Prediction functions
# ---------------------------------------------------------------------------


def predict_schnet(
    model: SchNetModule,
    loader: DataLoader,
    device: torch.device | str,
) -> np.ndarray:
    """Run inference with a trained SchNet model.

    Args:
        model: Trained ``SchNetModule``.
        loader: DataLoader with evaluation data.
        device: ``torch.device`` or string.

    Returns:
        1-D numpy array of predictions.
    """
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(preds)


def predict_gcn(
    model: GCNRegressor,
    loader: DataLoader,
    device: torch.device | str,
) -> np.ndarray:
    """Run inference with a trained GCN model.

    Args:
        model: Trained ``GCNRegressor``.
        loader: DataLoader with evaluation data.
        device: ``torch.device`` or string.

    Returns:
        1-D numpy array of predictions.
    """
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(preds)


def predict_gine(
    model: GINERegressor,
    loader: DataLoader,
    device: torch.device | str,
) -> np.ndarray:
    """Run inference with a trained GINE model.

    Args:
        model: Trained ``GINERegressor``.
        loader: DataLoader with evaluation data.
        device: ``torch.device`` or string.

    Returns:
        1-D numpy array of predictions.
    """
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(preds)
