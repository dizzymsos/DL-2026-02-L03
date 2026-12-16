"""Configuracion central

Todos los valores fijos del experimento: 
rutas, semillas, presupuesto de entrenamiento y espacios de busqueda de Optuna"""
from pathlib import Path

# ---------------------------------------------------------------- Rutas
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
RESULTS_DIR = ROOT_DIR / "results"
OPTUNA_DB = f"sqlite:///{(RESULTS_DIR / 'optuna.db').as_posix()}"

# ---------------------------------------------------------------- Semillas
SEED = 42                       # semilla de la busqueda
FINAL_SEEDS = (42, 123, 2026)   # repeticiones finales

# ---------------------------------------------------------------- Opciones del experimento
DATASETS = ("olivetti", "lfw")
ENCODERS = ("cae", "cvae", "caae")
LATENT_DIMS = (32, 64)
CLASSIFIERS = ("cnn1d", "fcn")

# ---------------------------------------------------------------- Datos
IMG_SIZE = 64        # imagenes grises de 64 x 64, valores en [0, 1]
TEST_SIZE = 0.25     # primero se reserva 25 % para TEST
VAL_SIZE = 0.20      # del 75 % restante, 20 % para VAL (~60/15/25)

# LFW (versión funneled de sklearn). Las fotos originales son 250 x 250.
# POR CONFIRMAR: el PPT pide usar "el subconjunto del laboratorio anterior".
LFW_MIN_FACES = 10                 # fotos mínimas por identidad
LFW_CROP = ((69, 197), (61, 189))  # (filas, columnas): recorte cuadrado 128 x 128
LFW_RESIZE = 0.5                   # 128 x 0.5 = 64 -> imágenes de 64 x 64

# ---------------------------------------------------------------- Autoencoders
BATCH_SIZE = 32
EPOCHS_AE = 30       # segun notebook
LR_AE = 1e-3         # Adam del notebook
PATIENCE = 10        # parada temprana (AE y clasificadores)
MIN_DELTA_AE = 1e-6  # mejora minima de la perdida de VAL

# CVAE: peso de la KL. 
"""ejemplo del ppt, escoger y justificar opción"""
BETA_KL = 0.1

# CAAE: peso de la perdida adversarial del encoder.
"""ppt no da valor, hay q definirlo y justificarlo"""
LAMBDA_ADV = 1.0
# CAAE: lr de opt_E y opt_D. Con Adam, el paso casi no depende de lambda_adv,
# así que la fuerza adversarial se controla con este lr (validado con VAL).
LR_ADV = 1e-4 
# ---------------------------------------------------------------- Clasificadores
EPOCHS_CLF = 50      # hasta 50 epocas por trial

CNN1D_BOTTLENECK = 8     # canales de la conv 1x1 antes del Flatten en la CNN 1D propia (elegida)
FCN_KERNELS = (7, 5, 3)  # kernels fijos de la FCN-1D

# ---------------------------------------------------------------- Optuna
N_TRIALS = 10                # trials por study
SAMPLER_STARTUP_TRIALS = 3   # TPESampler
PRUNER_STARTUP_TRIALS = 3    # MedianPruner: activar tras 3 trials,
PRUNER_WARMUP_STEPS = 10     # 10 epocas,
PRUNER_INTERVAL_STEPS = 5    # y revisar cada 5 epocas

# Espacios de busqueda. Se fijan antes de mirar VAL.
SEARCH_SPACES = {
    "cnn1d": {
        "lr": (1e-4, 3e-3),            # escala log
        "weight_decay": (1e-6, 1e-3),  # escala log
        "batch_size": [16, 32],
        "channels": [16, 32],
        "kernel": [3, 5],
        "dropout": [0.0, 0.2, 0.4],
    },
    "fcn": {
        "lr": (1e-4, 3e-3),
        "weight_decay": (1e-6, 1e-3),
        "batch_size": [16, 32],
        "width": [16, 32],             # capas [w, 2w, w]
    },
}


def study_name(dataset: str, encoder: str, latent_dim: int, classifier: str) -> str:
    """Nombre único por base, encoder, dimension y clasificador"""
    return f"{dataset}_{encoder}_d{latent_dim}_{classifier}"