"""Autoencoder variacional convolucional"""
import torch
from torch import nn

from src.models.blocks import FEATURES_DIM, ConvDecoder, ConvFeatures


class CVAE(nn.Module):
    """x [B, 1, 64, 64] -> (mu, logvar) [B, d] -> z muestreado -> x_hat [B, 1, 64, 64].

    - Entrenamiento: z = mu + exp(0.5 * logvar) * eps, con eps ~ N(0, I).
    - Reconocimiento: se usa mu como código determinista.
    La pérdida (reconstrucción + beta * KL) se calcula en training/.
    """

    def __init__(self, latent_dim=32):
        super().__init__()
        self.latent_dim = latent_dim
        self.features = ConvFeatures()
        # Dos cabezas, definidas aquí y no en cada lote (A10)
        self.to_mu = nn.Linear(FEATURES_DIM, latent_dim)
        self.to_logvar = nn.Linear(FEATURES_DIM, latent_dim)
        self.decoder = ConvDecoder(latent_dim)

    def encode_distribution(self, x):
        """Parámetros de q(z|x): mu y logvar, ambos [B, d]."""
        h = self.features(x)
        return self.to_mu(h), self.to_logvar(h)

    @staticmethod
    def reparameterize(mu, logvar):
        """z = mu + std * eps (A11). El gradiente llega a mu y logvar."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def encode(self, x):
        """Código facial para el clasificador: la media mu [B, d]"""
        mu, _ = self.encode_distribution(x)
        return mu

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        """Devuelve (x_hat, mu, logvar); los tres se necesitan para la pérdida."""
        mu, logvar = self.encode_distribution(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar