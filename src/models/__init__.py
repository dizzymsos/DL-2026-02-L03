"""Autoencoders y clasificadores."""
from src.models.blocks import ConvDecoder, ConvFeatures
from src.models.cae import CAE
from src.models.cvae import CVAE
from src.models.caae import CAAE, LatentDiscriminator
from src.models.cnn1d import CNN1D
from src.models.fcn import FCNClassifier
from src.models.factory import build_autoencoder, build_classifier