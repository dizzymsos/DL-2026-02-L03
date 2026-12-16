"""Crea autoencoders y clasificadores a partir de su nombre."""
from src.models.caae import CAAE
from src.models.cae import CAE
from src.models.cnn1d import CNN1D
from src.models.cvae import CVAE
from src.models.fcn import FCNClassifier

AUTOENCODERS = {"cae": CAE, "cvae": CVAE, "caae": CAAE}


def build_autoencoder(name, latent_dim):
    if name not in AUTOENCODERS:
        raise ValueError(f"Encoder desconocido: {name}. Opciones: {list(AUTOENCODERS)}")
    return AUTOENCODERS[name](latent_dim)


def build_classifier(name, latent_dim, n_classes, config):
    """`config` es el diccionario de hiperparámetros de un trial de Optuna."""
    if name == "cnn1d":
        return CNN1D(latent_dim, n_classes, channels=config["channels"],
                     kernel=config["kernel"], dropout=config["dropout"])
    if name == "fcn":
        return FCNClassifier(latent_dim, n_classes, width=config["width"])
    raise ValueError(f"Clasificador desconocido: {name}. Opciones: ['cnn1d', 'fcn']")