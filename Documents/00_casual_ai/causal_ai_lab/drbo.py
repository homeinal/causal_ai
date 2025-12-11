"""
drbo.py: DAG Recovery via Bayesian Optimization

Implementation of the DrBO algorithm for causal structure discovery.
[Source 1: DrBO - DAG Recovery via Bayesian Optimization]

Key Components:
- Low-rank DAG representation for unconstrained optimization
- Dropout Neural Network as surrogate model
- Thompson Sampling acquisition function
- BIC scoring function
- Continual training strategy
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional, List, Dict, Any
import networkx as nx
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


class LowRankDAGSpace:
    """
    Low-rank DAG representation for unconstrained optimization.
    [Source 1: DrBO - Low-rank parameterization of DAG space]
    
    Represents adjacency matrix A as A = U @ V.T where U, V ∈ R^(d×k)
    This transforms the constrained DAG search into unconstrained optimization.
    """
    
    def __init__(self, num_nodes: int, rank: int = None):
        """
        Initialize low-rank DAG space.
        
        Args:
            num_nodes: Number of nodes in DAG
            rank: Rank for low-rank approximation (default: num_nodes // 2)
        """
        self.num_nodes = num_nodes
        self.rank = rank if rank is not None else max(2, num_nodes // 2)
        
        # Initialize U and V matrices
        self.U = np.random.randn(num_nodes, self.rank) * 0.1
        self.V = np.random.randn(num_nodes, self.rank) * 0.1
    
    def to_adjacency(self, threshold: float = 0.3) -> np.ndarray:
        """
        Convert low-rank representation to adjacency matrix.
        
        Args:
            threshold: Threshold for edge existence
            
        Returns:
            Binary adjacency matrix
        """
        # Compute A = U @ V.T
        A = self.U @ self.V.T
        
        # Apply sigmoid for soft thresholding
        A = 1 / (1 + np.exp(-A))
        
        # Remove self-loops
        np.fill_diagonal(A, 0)
        
        # Threshold to binary
        A_binary = (A > threshold).astype(float)
        
        # Enforce DAG constraint by keeping upper triangular after topological sort
        # Simple heuristic: use magnitude-based ordering
        node_scores = np.sum(A, axis=0) - np.sum(A, axis=1)
        order = np.argsort(node_scores)
        
        # Reorder and keep upper triangular
        A_ordered = A_binary[order][:, order]
        A_dag = np.triu(A_ordered, k=1)
        
        # Revert to original ordering
        inv_order = np.argsort(order)
        A_dag = A_dag[inv_order][:, inv_order]
        
        return A_dag
    
    def from_vector(self, vec: np.ndarray):
        """
        Set U and V from flattened vector.
        
        Args:
            vec: Flattened vector of length 2 * num_nodes * rank
        """
        uv_size = self.num_nodes * self.rank
        self.U = vec[:uv_size].reshape(self.num_nodes, self.rank)
        self.V = vec[uv_size:].reshape(self.num_nodes, self.rank)
    
    def to_vector(self) -> np.ndarray:
        """Convert U and V to flattened vector."""
        return np.concatenate([self.U.flatten(), self.V.flatten()])
    
    def vector_dim(self) -> int:
        """Return dimension of the parameter vector."""
        return 2 * self.num_nodes * self.rank
    
    def sample_random(self) -> np.ndarray:
        """Sample a random DAG in vector representation."""
        return np.random.randn(self.vector_dim()) * 0.5


class DropoutSurrogate(nn.Module):
    """
    Dropout Neural Network as surrogate model for Bayesian Optimization.
    [Source 1, idx 30: DrBO - Dropout NN replaces Gaussian Process]
    
    Uses MC Dropout for uncertainty estimation.
    """
    
    def __init__(
        self, 
        input_dim: int, 
        hidden_dims: List[int] = [64, 32],
        dropout_rate: float = 0.1
    ):
        """
        Initialize Dropout Surrogate.
        
        Args:
            input_dim: Input dimension (DAG vector size)
            hidden_dims: List of hidden layer dimensions
            dropout_rate: Dropout probability
        """
        super().__init__()
        
        self.dropout_rate = dropout_rate
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer (score prediction)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Training history for continual learning
        self.training_data: List[Tuple[np.ndarray, float]] = []
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)
    
    def predict_with_uncertainty(
        self, 
        x: np.ndarray, 
        n_samples: int = 20
    ) -> Tuple[float, float]:
        """
        Predict with uncertainty using MC Dropout.
        [Source 1: DrBO - Uncertainty quantification via dropout sampling]
        
        Args:
            x: Input DAG vector
            n_samples: Number of forward passes for MC estimation
            
        Returns:
            (mean prediction, std prediction)
        """
        self.train()  # Keep dropout active
        
        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
        
        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                pred = self.forward(x_tensor).item()
                predictions.append(pred)
        
        return np.mean(predictions), np.std(predictions)
    
    def add_observation(self, dag_vec: np.ndarray, score: float):
        """
        Add new observation for continual training.
        [Source 1: DrBO - Continual training without full retraining]
        
        Args:
            dag_vec: DAG vector representation
            score: Observed score for this DAG
        """
        self.training_data.append((dag_vec.copy(), score))
    
    def continual_train(
        self, 
        n_epochs: int = 10, 
        lr: float = 0.001,
        batch_size: int = 32
    ):
        """
        Perform continual training on accumulated data.
        [Source 1: DrBO - Incremental model updates]
        
        Args:
            n_epochs: Number of training epochs
            lr: Learning rate
            batch_size: Batch size for training
        """
        if len(self.training_data) < 2:
            return
        
        # Prepare data
        X = np.array([d[0] for d in self.training_data])
        y = np.array([d[1] for d in self.training_data])
        
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
        # Create dataset
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, 
            batch_size=min(batch_size, len(dataset)),
            shuffle=True
        )
        
        # Optimizer (warm start)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        self.train()
        for _ in range(n_epochs):
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                pred = self.forward(batch_x)
                loss = criterion(pred, batch_y)
                loss.backward()
                optimizer.step()


def bic_score(adjacency: np.ndarray, data: np.ndarray) -> float:
    """
    Compute BIC (Bayesian Information Criterion) score for a DAG.
    [Source 1: DrBO - BIC scoring function]
    
    BIC = -2 * log_likelihood + k * log(n)
    
    For linear Gaussian model:
    log_likelihood ∝ -n/2 * sum_j(log(RSS_j / n))
    
    Args:
        adjacency: Binary adjacency matrix
        data: Data matrix (n_samples, num_nodes)
        
    Returns:
        BIC score (lower is better)
    """
    n_samples, num_nodes = data.shape
    
    total_log_likelihood = 0
    total_params = 0
    
    for j in range(num_nodes):
        # Find parents of node j
        parents = np.where(adjacency[:, j] != 0)[0]
        
        if len(parents) == 0:
            # No parents: variance of node j
            residuals = data[:, j] - np.mean(data[:, j])
            rss = np.sum(residuals ** 2)
            n_params = 1  # Just the mean
        else:
            # Regress node j on its parents
            X_parents = data[:, parents]
            y = data[:, j]
            
            reg = LinearRegression()
            reg.fit(X_parents, y)
            predictions = reg.predict(X_parents)
            
            rss = np.sum((y - predictions) ** 2)
            n_params = len(parents) + 1  # Coefficients + intercept
        
        # Avoid log(0)
        rss = max(rss, 1e-10)
        
        # Log-likelihood contribution
        log_lik = -n_samples / 2 * np.log(rss / n_samples)
        total_log_likelihood += log_lik
        total_params += n_params
    
    # BIC = -2 * log_likelihood + k * log(n)
    bic = -2 * total_log_likelihood + total_params * np.log(n_samples)
    
    return bic


def structural_hamming_distance(adj_true: np.ndarray, adj_pred: np.ndarray) -> int:
    """
    Compute Structural Hamming Distance between two DAGs.
    
    SHD = # of edge additions + # of edge deletions + # of edge reversals
    
    Args:
        adj_true: True adjacency matrix
        adj_pred: Predicted adjacency matrix
        
    Returns:
        SHD score
    """
    # Edge differences
    diff = adj_true != adj_pred
    
    # Count additions (pred has edge, true doesn't) and deletions
    additions = np.sum((adj_pred == 1) & (adj_true == 0))
    deletions = np.sum((adj_pred == 0) & (adj_true == 1))
    
    # Reversals: edge exists in both but different direction
    reversals = 0
    n = adj_true.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            # Check if edge is reversed
            if adj_true[i, j] == 1 and adj_pred[j, i] == 1:
                reversals += 1
            elif adj_true[j, i] == 1 and adj_pred[i, j] == 1:
                reversals += 1
    
    return int(additions + deletions + reversals)


class DrBOOptimizer:
    """
    DrBO: DAG Recovery via Bayesian Optimization.
    [Source 1: DrBO - Main optimization algorithm]
    
    Uses:
    - Low-rank DAG parameterization
    - Dropout NN surrogate
    - Thompson Sampling acquisition
    - Continual training
    """
    
    def __init__(
        self,
        num_nodes: int,
        rank: Optional[int] = None,
        n_initial: int = 10,
        dropout_rate: float = 0.1
    ):
        """
        Initialize DrBO optimizer.
        
        Args:
            num_nodes: Number of nodes in DAG
            rank: Low-rank approximation rank
            n_initial: Number of initial random samples
            dropout_rate: Dropout rate for surrogate
        """
        self.num_nodes = num_nodes
        self.n_initial = n_initial
        
        # Initialize search space
        self.dag_space = LowRankDAGSpace(num_nodes, rank)
        
        # Initialize surrogate model
        input_dim = self.dag_space.vector_dim()
        self.surrogate = DropoutSurrogate(
            input_dim=input_dim,
            hidden_dims=[64, 32],
            dropout_rate=dropout_rate
        )
        
        # History
        self.history: List[Dict[str, Any]] = []
        self.best_score = float('inf')
        self.best_dag = None
    
    def thompson_sampling(self, n_candidates: int = 100) -> np.ndarray:
        """
        Thompson Sampling acquisition function.
        [Source 1: DrBO - Thompson Sampling for exploration-exploitation]
        
        Args:
            n_candidates: Number of candidate DAGs to evaluate
            
        Returns:
            Best candidate DAG vector
        """
        best_sampled_score = float('inf')
        best_candidate = None
        
        for _ in range(n_candidates):
            # Sample random candidate
            candidate = self.dag_space.sample_random()
            
            # Sample from posterior using MC Dropout
            mean, std = self.surrogate.predict_with_uncertainty(candidate)
            
            # Thompson sample: draw from posterior
            sampled_score = np.random.normal(mean, std + 1e-6)
            
            if sampled_score < best_sampled_score:
                best_sampled_score = sampled_score
                best_candidate = candidate
        
        return best_candidate
    
    def optimize(
        self,
        data: np.ndarray,
        n_iterations: int = 50,
        verbose: bool = True
    ) -> Tuple[np.ndarray, float]:
        """
        Run DrBO optimization.
        [Source 1: DrBO - Main optimization loop]
        
        Args:
            data: Observational data (n_samples, num_nodes)
            n_iterations: Number of optimization iterations
            verbose: Whether to print progress
            
        Returns:
            (best_adjacency_matrix, best_score)
        """
        if verbose:
            print("=== DrBO Optimization ===")
            print(f"Nodes: {self.num_nodes}, Iterations: {n_iterations}")
        
        # Phase 1: Initial random exploration
        if verbose:
            print(f"\nPhase 1: Random exploration ({self.n_initial} samples)")
        
        for i in range(self.n_initial):
            dag_vec = self.dag_space.sample_random()
            self.dag_space.from_vector(dag_vec)
            adj = self.dag_space.to_adjacency()
            
            score = bic_score(adj, data)
            
            self.surrogate.add_observation(dag_vec, score)
            self.history.append({
                'iteration': i,
                'score': score,
                'phase': 'exploration'
            })
            
            if score < self.best_score:
                self.best_score = score
                self.best_dag = adj.copy()
        
        # Initial training of surrogate
        self.surrogate.continual_train(n_epochs=50)
        
        # Phase 2: Bayesian Optimization with Thompson Sampling
        if verbose:
            print(f"\nPhase 2: Bayesian Optimization ({n_iterations} iterations)")
        
        for i in range(n_iterations):
            # Thompson Sampling to select candidate
            candidate = self.thompson_sampling(n_candidates=50)
            
            # Evaluate candidate
            self.dag_space.from_vector(candidate)
            adj = self.dag_space.to_adjacency()
            score = bic_score(adj, data)
            
            # Update surrogate
            self.surrogate.add_observation(candidate, score)
            
            # Continual training (every 5 iterations)
            if (i + 1) % 5 == 0:
                self.surrogate.continual_train(n_epochs=10)
            
            # Track history
            self.history.append({
                'iteration': self.n_initial + i,
                'score': score,
                'phase': 'optimization'
            })
            
            # Update best
            if score < self.best_score:
                self.best_score = score
                self.best_dag = adj.copy()
                if verbose:
                    print(f"  Iter {i+1}: New best score = {score:.2f}")
        
        if verbose:
            print(f"\nOptimization complete. Best BIC score: {self.best_score:.2f}")
        
        return self.best_dag, self.best_score
    
    def get_optimization_history(self) -> List[Dict[str, Any]]:
        """Return optimization history."""
        return self.history


if __name__ == "__main__":
    # Demo usage
    from data_gen import LinearGaussianSCM
    
    print("=== DrBO Demo ===\n")
    
    # Generate synthetic data
    scm = LinearGaussianSCM(num_nodes=5, edge_prob=0.4, seed=42)
    data = scm.generate_observational(500)
    true_adj = scm.get_adjacency_matrix()
    
    print(f"True DAG edges: {int(np.sum(true_adj))}")
    print(f"Data shape: {data.shape}")
    
    # Run DrBO
    optimizer = DrBOOptimizer(num_nodes=5, n_initial=10)
    best_adj, best_score = optimizer.optimize(data, n_iterations=30, verbose=True)
    
    # Evaluate
    shd = structural_hamming_distance(true_adj, best_adj)
    print(f"\nStructural Hamming Distance: {shd}")
    print(f"\nTrue adjacency:\n{true_adj.astype(int)}")
    print(f"\nDiscovered adjacency:\n{best_adj.astype(int)}")
