"""FCN-1D de tsai como clasificador cargable.

Arquitectura: 3 bloques Conv1d + BN + ReLU con canales [w, 2w, w] y
kernels 7, 5 y 3, promedio global y Linear(w -> C).
Se carga la arquitectura y se entrena desde cero sobre z (sin pesos preentrenados).
"""
from torch import nn

from src.config import FCN_KERNELS


class FCNClassifier(nn.Module):
    def __init__(self, latent_dim, n_classes, width=16, kernels=FCN_KERNELS):
        super().__init__()
        from tsai.models.FCN import FCN   # importación aquí: solo se exige tsai si se usa la FCN
        self.latent_dim = latent_dim
        self.net = FCN(c_in=1, c_out=n_classes,
                       layers=[width, 2 * width, width], kss=list(kernels))

    def forward(self, z):
        assert z.ndim == 2 and z.shape[1] == self.latent_dim, "Se espera z con forma [B, d]"
        return self.net(z.unsqueeze(1))   # [B, d] -> [B, 1, d] -> [B, C]