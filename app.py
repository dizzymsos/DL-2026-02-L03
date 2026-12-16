"""Interfaz web del Laboratorio 03 (PPT diapo 76).

Una foto pasa por el encoder congelado; su código z se normaliza con las
estadísticas de TRAIN y lo clasifica la CNN 1D propia o la FCN-1D.
Muestra la identidad real, la predicción y la reconstrucción.

Uso (desde la raíz del proyecto, después de correr main.py --stage final):
    streamlit run app.py
"""
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.config import DATASETS, FINAL_SEEDS, IMG_SIZE, RESULTS_DIR
from src.data import load_dataset, load_splits
from src.features import normalize
from src.models import build_autoencoder, build_classifier
from src.utils import load_checkpoint

ENC_NAMES = {"cae": "CAE", "cvae": "CVAE", "caae": "CAAE"}
CLF_NAMES = {"cnn1d": "CNN 1D propia", "fcn": "FCN-1D (tsai)"}
DEVICE = torch.device("cpu")   # la interfaz infiere de a una foto: CPU basta


# ------------------------------------------------------------------ carga (con caché)
@st.cache_resource(show_spinner="Cargando la base...")
def get_data(dataset):
    X, y = load_dataset(dataset)
    splits = load_splits(RESULTS_DIR / "splits" / f"{dataset}_splits.npz")
    names = None
    if dataset == "lfw":
        from src.data.lfw import lfw_names
        names = lfw_names()
    return X, y, splits, names


@st.cache_resource(show_spinner="Cargando modelos...")
def get_models(dataset, encoder, d, classifier, seed, n_classes):
    base = RESULTS_DIR / dataset
    enc_ckpt = load_checkpoint(base / "encoders" / f"{encoder}_d{d}_s{seed}.pt")
    autoencoder = build_autoencoder(encoder, d)
    autoencoder.load_state_dict(enc_ckpt["weights"])
    autoencoder.eval()

    codes_ckpt = load_checkpoint(base / "codes" / f"{encoder}_d{d}_s{seed}.pt")
    mean, std = codes_ckpt["mean"], codes_ckpt["std"]   # normalización de TRAIN

    clf_ckpt = load_checkpoint(base / "final" / f"{encoder}_d{d}_{classifier}_s{seed}.pt")
    clf = build_classifier(classifier, d, n_classes, clf_ckpt["config"])
    clf.load_state_dict(clf_ckpt["weights"])
    clf.eval()
    return autoencoder, clf, mean, std


def available_runs(dataset):
    """Combinaciones con clasificador final guardado: (encoder, d, clasificador, semilla)."""
    runs = []
    for path in sorted((RESULTS_DIR / dataset / "final").glob("*_s*.pt")):
        encoder, d, classifier, seed = path.stem.split("_")
        runs.append((encoder, int(d[1:]), classifier, int(seed[1:])))
    return runs


def to_model_input(image):
    """Foto subida -> [1, 1, 64, 64] en gris y valores en [0, 1]."""
    img = ImageOps.fit(ImageOps.grayscale(image), (IMG_SIZE, IMG_SIZE))
    return torch.from_numpy(np.asarray(img, dtype="float32") / 255.0)[None, None]


def label(ident, names):
    return f"{ident} · {names[ident]}" if names else f"ID {ident}"


@torch.no_grad()
def recognize(x, autoencoder, clf, mean, std, top=5):
    z = autoencoder.encode(x)                  # en el CVAE, encode devuelve mu
    x_hat = autoencoder.decode(z)
    probs = torch.softmax(clf(normalize(z, mean, std)), dim=1)[0]
    p, idx = probs.topk(min(top, len(probs)))
    return x_hat[0, 0].numpy(), idx.tolist(), p.tolist()


# ------------------------------------------------------------------ interfaz
st.set_page_config(page_title="Reconocimiento de rostros", layout="wide")
st.title("Codificación y reconocimiento de rostros")
st.caption("Encoder congelado → código z → clasificador 1D. Laboratorio 03, Deep Learning UCN.")

with st.sidebar:
    st.header("Configuración")
    datasets = [ds for ds in DATASETS if available_runs(ds)]
    if not datasets:
        st.error("No hay modelos finales. Corre primero: python main.py --dataset <base> --stage final")
        st.stop()
    dataset = st.selectbox("Base", datasets, format_func=str.capitalize)
    runs = available_runs(dataset)
    encoder = st.selectbox("Codificador", sorted({r[0] for r in runs}, key=list(ENC_NAMES).index),
                           format_func=ENC_NAMES.get)
    d = st.selectbox("Dimensión del código d", sorted({r[1] for r in runs if r[0] == encoder}))
    classifier = st.radio("Clasificador", sorted({r[2] for r in runs if r[:2] == (encoder, d)}),
                          format_func=CLF_NAMES.get)
    seeds = sorted({r[3] for r in runs if r[:3] == (encoder, d, classifier)},
                   key=lambda s: FINAL_SEEDS.index(s) if s in FINAL_SEEDS else 99)
    seed = st.selectbox("Semilla del modelo", seeds)

X, y, splits, names = get_data(dataset)
n_classes = int(y.max()) + 1
autoencoder, clf, mean, std = get_models(dataset, encoder, d, classifier, seed, n_classes)

source = st.radio("Foto de entrada", ["Imagen de TEST", "Subir una foto"], horizontal=True)
if source == "Imagen de TEST":
    test_idx = splits["test"]
    pos = st.slider("Imagen de TEST", 0, len(test_idx) - 1, 0)
    sample = int(test_idx[pos])
    x = torch.from_numpy(X[sample:sample + 1])
    real = int(y[sample])
else:
    st.info("La foto se pasa a gris y se recorta a 64 × 64. Para que tenga sentido, "
            "debe ser una persona de la base (reconocimiento cerrado).")
    upload = st.file_uploader("Foto de un rostro", type=["png", "jpg", "jpeg"])
    if upload is None:
        st.stop()
    x = to_model_input(Image.open(upload))
    real = None

x_hat, top_ids, top_probs = recognize(x, autoencoder, clf, mean, std)
pred = top_ids[0]

col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Foto de entrada")
    st.image(x[0, 0].numpy(), clamp=True, width="stretch")
    st.write(f"**Identidad real:** {label(real, names)}" if real is not None
             else "**Identidad real:** desconocida (foto subida)")
with col2:
    st.subheader("Reconstrucción")
    st.image(x_hat, clamp=True, width="stretch")
    mse = float(((x_hat - x[0, 0].numpy()) ** 2).mean())
    st.write(f"**MSE por píxel:** {mse:.5f}")
with col3:
    st.subheader("Predicción")
    example = int(splits["train"][y[splits["train"]] == pred][0])   # una foto TRAIN de esa identidad
    st.image(X[example, 0], clamp=True, width="stretch",
             caption="Ejemplo de TRAIN de la identidad predicha")
    if real is None:
        st.write(f"**Predicción:** {label(pred, names)}")
    elif pred == real:
        st.success(f"Correcto: {label(pred, names)}")
    else:
        st.error(f"Incorrecto: predijo {label(pred, names)}")

st.subheader("Cinco identidades más probables")
st.table({"Identidad": [label(i, names) for i in top_ids],
          "Probabilidad": [f"{p:.3f}" for p in top_probs]})