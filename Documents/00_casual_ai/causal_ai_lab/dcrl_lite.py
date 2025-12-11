"""
dcrl_lite.py: Simplified Diffusion-based Causal Representation Learning

A lightweight implementation of DCRL concepts using VAE instead of full diffusion.
[Source 3: DCRL - Causal Representation Learning with Weak Supervision]

This is a Proof of Concept implementation focusing on:
- Weak supervision with intervention pairs
- Latent variable inference
- Intervention detection
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Optional, List, Dict, Any


class CausalEncoder(nn.Module):
    """
    Encoder network for causal representation learning.
    [Source 3: DCRL - Encoder maps observations to latent causal factors]
    
    Maps input x to latent representation e.
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: List[int] = [64, 32]
    ):
        """
        Initialize encoder.
        
        Args:
            input_dim: Dimension of input observations
            latent_dim: Dimension of latent space
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Build encoder network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # VAE-style: output mean and log-variance
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution parameters.
        
        Args:
            x: Input tensor (batch_size, input_dim)
            
        Returns:
            (mu, logvar) for latent distribution
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for sampling.
        [Source 3: DCRL - Stochastic encoding]
        
        Args:
            mu: Mean of latent distribution
            logvar: Log-variance of latent distribution
            
        Returns:
            Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std


class CausalDecoder(nn.Module):
    """
    Decoder network for reconstruction.
    [Source 3: DCRL - Decoder reconstructs observations from latent factors]
    """
    
    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: List[int] = [32, 64]
    ):
        """
        Initialize decoder.
        
        Args:
            latent_dim: Dimension of latent space
            output_dim: Dimension of output (should match input_dim)
            hidden_dims: Hidden layer dimensions
        """
        super().__init__()
        
        layers = []
        prev_dim = latent_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.LeakyReLU(0.2)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector to reconstruction.
        
        Args:
            z: Latent tensor (batch_size, latent_dim)
            
        Returns:
            Reconstructed observation
        """
        return self.decoder(z)


class InterventionDetector(nn.Module):
    """
    Module to detect which latent variable was intervened.
    [Source 3: DCRL - Intervention detection from latent differences]
    
    Given (e, e_tilde), predicts which dimension was intervened.
    """
    
    def __init__(self, latent_dim: int, hidden_dim: int = 32):
        """
        Initialize intervention detector.
        
        Args:
            latent_dim: Dimension of latent space
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        # Input: concatenated [e, e_tilde, |e - e_tilde|]
        input_dim = latent_dim * 3
        
        self.detector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)  # Softmax applied in loss
        )
    
    def forward(
        self, 
        e: torch.Tensor, 
        e_tilde: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict intervention target.
        
        Args:
            e: Original latent representation
            e_tilde: Intervened latent representation
            
        Returns:
            Logits for each dimension being the intervention target
        """
        diff = torch.abs(e - e_tilde)
        combined = torch.cat([e, e_tilde, diff], dim=-1)
        return self.detector(combined)


class CausalVAE(nn.Module):
    """
    Causal VAE for weak-supervision based representation learning.
    [Source 3: DCRL - Simplified VAE-based implementation]
    
    Instead of full diffusion model, uses VAE with intervention-aware training.
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: List[int] = [64, 32],
        beta: float = 1.0
    ):
        """
        Initialize Causal VAE.
        
        Args:
            input_dim: Input dimension
            latent_dim: Latent space dimension
            hidden_dims: Hidden layer dimensions
            beta: Weight for KL divergence (beta-VAE)
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.beta = beta
        
        # Components
        self.encoder = CausalEncoder(input_dim, latent_dim, hidden_dims)
        self.decoder = CausalDecoder(latent_dim, input_dim, hidden_dims[::-1])
        self.intervention_detector = InterventionDetector(latent_dim)
    
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode input to latent space.
        
        Args:
            x: Input tensor
            
        Returns:
            (z, mu, logvar)
        """
        mu, logvar = self.encoder(x)
        z = self.encoder.sample(mu, logvar)
        return z, mu, logvar
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to reconstruction."""
        return self.decoder(z)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Full forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with reconstruction, mu, logvar, z
        """
        z, mu, logvar = self.encode(x)
        recon = self.decode(z)
        
        return {
            'reconstruction': recon,
            'mu': mu,
            'logvar': logvar,
            'z': z
        }
    
    def intervention_forward(
        self,
        x_0: torch.Tensor,
        x_tilde: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for intervention pair.
        [Source 3: DCRL - Paired data processing]
        
        Args:
            x_0: Original observation
            x_tilde: Intervened observation
            
        Returns:
            Dictionary with all intermediate representations and predictions
        """
        # Encode both
        z_0, mu_0, logvar_0 = self.encode(x_0)
        z_tilde, mu_tilde, logvar_tilde = self.encode(x_tilde)
        
        # Reconstruct
        recon_0 = self.decode(z_0)
        recon_tilde = self.decode(z_tilde)
        
        # Detect intervention
        intervention_logits = self.intervention_detector(mu_0, mu_tilde)
        
        return {
            'z_0': z_0,
            'z_tilde': z_tilde,
            'mu_0': mu_0,
            'mu_tilde': mu_tilde,
            'logvar_0': logvar_0,
            'logvar_tilde': logvar_tilde,
            'recon_0': recon_0,
            'recon_tilde': recon_tilde,
            'intervention_logits': intervention_logits
        }
    
    def detect_intervention(
        self,
        x_0: np.ndarray,
        x_tilde: np.ndarray
    ) -> np.ndarray:
        """
        Detect which variable was intervened.
        [Source 3: DCRL - Intervention detection logic]
        
        Args:
            x_0: Original observations (n_samples, input_dim)
            x_tilde: Intervened observations (n_samples, input_dim)
            
        Returns:
            Predicted intervention targets (n_samples,)
        """
        self.eval()
        
        with torch.no_grad():
            x_0_t = torch.tensor(x_0, dtype=torch.float32)
            x_tilde_t = torch.tensor(x_tilde, dtype=torch.float32)
            
            outputs = self.intervention_forward(x_0_t, x_tilde_t)
            logits = outputs['intervention_logits']
            predictions = torch.argmax(logits, dim=-1)
        
        return predictions.numpy()


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    VAE loss: reconstruction + KL divergence.
    
    Args:
        recon: Reconstructed tensor
        target: Target tensor
        mu: Latent mean
        logvar: Latent log-variance
        beta: KL weight
        
    Returns:
        (total_loss, loss_dict)
    """
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(recon, target, reduction='mean')
    
    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    
    total = recon_loss + beta * kl_loss
    
    return total, {
        'recon_loss': recon_loss.item(),
        'kl_loss': kl_loss.item(),
        'total_loss': total.item()
    }


def intervention_loss(
    logits: torch.Tensor,
    targets: torch.Tensor
) -> torch.Tensor:
    """
    Cross-entropy loss for intervention detection.
    
    Args:
        logits: Predicted intervention logits
        targets: True intervention targets
        
    Returns:
        Loss value
    """
    return F.cross_entropy(logits, targets)


class DCRLTrainer:
    """
    Trainer for Causal VAE with intervention supervision.
    [Source 3: DCRL - Training procedure]
    """
    
    def __init__(
        self,
        model: CausalVAE,
        lr: float = 1e-3,
        intervention_weight: float = 1.0
    ):
        """
        Initialize trainer.
        
        Args:
            model: CausalVAE model
            lr: Learning rate
            intervention_weight: Weight for intervention detection loss
        """
        self.model = model
        self.intervention_weight = intervention_weight
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        
        self.history = []
    
    def train_step(
        self,
        x_0: torch.Tensor,
        x_tilde: torch.Tensor,
        intervention_targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Single training step with intervention pairs.
        [Source 3: DCRL - Weak supervision training]
        
        Args:
            x_0: Original observations
            x_tilde: Intervened observations
            intervention_targets: True intervention targets
            
        Returns:
            Dictionary of losses
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        # Forward pass
        outputs = self.model.intervention_forward(x_0, x_tilde)
        
        # VAE losses for both
        loss_0, losses_0 = vae_loss(
            outputs['recon_0'], x_0,
            outputs['mu_0'], outputs['logvar_0'],
            self.model.beta
        )
        
        loss_tilde, losses_tilde = vae_loss(
            outputs['recon_tilde'], x_tilde,
            outputs['mu_tilde'], outputs['logvar_tilde'],
            self.model.beta
        )
        
        # Intervention detection loss
        int_loss = intervention_loss(
            outputs['intervention_logits'],
            intervention_targets
        )
        
        # Total loss
        total_loss = loss_0 + loss_tilde + self.intervention_weight * int_loss
        
        # Backward and update
        total_loss.backward()
        self.optimizer.step()
        
        return {
            'total_loss': total_loss.item(),
            'vae_loss': (loss_0 + loss_tilde).item(),
            'intervention_loss': int_loss.item()
        }
    
    def train(
        self,
        x_0: np.ndarray,
        x_tilde: np.ndarray,
        intervention_targets: np.ndarray,
        n_epochs: int = 100,
        batch_size: int = 64,
        verbose: bool = True
    ) -> List[Dict[str, float]]:
        """
        Full training loop.
        
        Args:
            x_0: Original observations
            x_tilde: Intervened observations
            intervention_targets: Intervention targets
            n_epochs: Number of training epochs
            batch_size: Batch size
            verbose: Whether to print progress
            
        Returns:
            Training history
        """
        # Create dataset
        dataset = TensorDataset(
            torch.tensor(x_0, dtype=torch.float32),
            torch.tensor(x_tilde, dtype=torch.float32),
            torch.tensor(intervention_targets, dtype=torch.long)
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        history = []
        
        for epoch in range(n_epochs):
            epoch_losses = []
            
            for batch_x0, batch_xt, batch_targets in loader:
                losses = self.train_step(batch_x0, batch_xt, batch_targets)
                epoch_losses.append(losses)
            
            # Average epoch losses
            avg_losses = {
                k: np.mean([l[k] for l in epoch_losses])
                for k in epoch_losses[0].keys()
            }
            history.append(avg_losses)
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{n_epochs}: "
                      f"Total={avg_losses['total_loss']:.4f}, "
                      f"VAE={avg_losses['vae_loss']:.4f}, "
                      f"Int={avg_losses['intervention_loss']:.4f}")
        
        self.history = history
        return history
    
    def evaluate_intervention_detection(
        self,
        x_0: np.ndarray,
        x_tilde: np.ndarray,
        true_targets: np.ndarray
    ) -> float:
        """
        Evaluate intervention detection accuracy.
        
        Args:
            x_0: Original observations
            x_tilde: Intervened observations
            true_targets: True intervention targets
            
        Returns:
            Detection accuracy
        """
        predictions = self.model.detect_intervention(x_0, x_tilde)
        accuracy = np.mean(predictions == true_targets)
        return float(accuracy)


if __name__ == "__main__":
    # Demo usage
    from data_gen import LinearGaussianSCM
    
    print("=== DCRL-Lite Demo ===\n")
    
    # Generate intervention pair data
    scm = LinearGaussianSCM(num_nodes=5, edge_prob=0.4, seed=42)
    x_0, x_tilde, targets = scm.generate_intervention_pairs(1000)
    
    print(f"Data shapes: x_0={x_0.shape}, x_tilde={x_tilde.shape}")
    print(f"Intervention target distribution: {np.bincount(targets)}")
    
    # Create and train model
    model = CausalVAE(
        input_dim=5,
        latent_dim=5,
        hidden_dims=[32, 16],
        beta=0.5
    )
    
    trainer = DCRLTrainer(model, lr=1e-3, intervention_weight=2.0)
    
    print("\nTraining Causal VAE...")
    history = trainer.train(
        x_0, x_tilde, targets,
        n_epochs=50,
        batch_size=64,
        verbose=True
    )
    
    # Evaluate
    print("\n=== Evaluation ===")
    
    # Test on held-out data
    x_0_test, x_tilde_test, targets_test = scm.generate_intervention_pairs(200)
    accuracy = trainer.evaluate_intervention_detection(x_0_test, x_tilde_test, targets_test)
    
    print(f"Intervention detection accuracy: {accuracy:.4f}")
    
    # Check latent representations
    model.eval()
    with torch.no_grad():
        z_test = model.encode(torch.tensor(x_0_test, dtype=torch.float32))[0].numpy()
    
    print(f"Latent representation shape: {z_test.shape}")
    print(f"Latent mean: {np.mean(z_test, axis=0)}")
    print(f"Latent std: {np.std(z_test, axis=0)}")
