"""Bloques convolucionales compartidos por CAE, CVAE y CAAE"""
from torch import nn

FEATURES_SHAPE = (64, 8, 8)    # salida de la última convolución
FEATURES_DIM = 64 * 8 * 8      # 4096 valores tras Flatten


class ConvFeatures(nn.Module):
    """Imagen [B, 1, 64, 64] -> features [B, 4096].

    Tres Conv2d (kernel 3, stride 2, padding 1) reducen 64 -> 32 -> 16 -> 8
    y los canales crecen 1 -> 16 -> 32 -> 64.
    """

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.net(x)


class ConvDecoder(nn.Module):
    """Código z [B, d] -> imagen reconstruida [B, 1, 64, 64] con píxeles en [0, 1].

    Linear expande a 4096, Unflatten recupera [64, 8, 8] y tres
    ConvTranspose2d (kernel 4, stride 2, padding 1) duplican 8 -> 16 -> 32 -> 64.
    """

    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, FEATURES_DIM), nn.ReLU(),
            nn.Unflatten(1, FEATURES_SHAPE),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)