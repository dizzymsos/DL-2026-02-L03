"""CNN 1D propia para clasificar el código z (PPT diapos 51-52).

Diseño del equipo, a partir del ejemplo del notebook (LatentCNN1D):
  1. BatchNorm1d después de cada Conv1d, para estabilizar el entrenamiento.
  2. Conv1d 1x1 antes del Flatten que comprime 2c canales a pocos canales
     en cada coordenada: el Flatten pasa de 2c * d a r * d valores y el
     Linear final queda mucho más pequeño, conservando la posición.

[B, d] -> [B, 1, d] -> Conv1d(1 -> c) + BN + ReLU -> Conv1d(c -> 2c) + BN + ReLU
       -> Conv1d(2c -> r, k=1) + ReLU -> Flatten [B, r * d] -> Dropout -> Linear(r * d -> C)
"""
from torch import nn

from src.config import CNN1D_BOTTLENECK


class CNN1D(nn.Module):
    def __init__(self, latent_dim, n_classes, channels=16, kernel=3,
                 dropout=0.2, bottleneck=CNN1D_BOTTLENECK):
        super().__init__()
        assert kernel % 2 == 1, "Usar kernel impar para conservar la longitud d"
        self.latent_dim = latent_dim
        pad = kernel // 2   # con stride 1, conserva la longitud d
        self.net = nn.Sequential(
            # bias=False: BatchNorm ya agrega un desplazamiento por canal
            nn.Conv1d(1, channels, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Conv1d(channels, 2 * channels, kernel, padding=pad, bias=False),
            nn.BatchNorm1d(2 * channels), nn.ReLU(),
            # 1x1: mezcla canales en cada coordenada, sin mezclar posiciones
            nn.Conv1d(2 * channels, bottleneck, kernel_size=1), nn.ReLU(),
            nn.Flatten(),                       # conserva la posición de cada coordenada
            nn.Dropout(dropout),
            nn.Linear(bottleneck * latent_dim, n_classes),   # logits, sin softmax
        )

    def forward(self, z):
        assert z.ndim == 2 and z.shape[1] == self.latent_dim, "Se espera z con forma [B, d]"
        return self.net(z.unsqueeze(1))         # [B, d] -> [B, 1, d]