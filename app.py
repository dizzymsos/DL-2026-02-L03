"""Interfaz web del Laboratorio 03 

Una foto pasa por el encoder congelado; su código z se normaliza con las
estadísticas de TRAIN y lo clasifica la CNN 1D propia o la FCN-1D.
Muestra la identidad real, la predicción y la reconstrucción.

Uso (desde la raíz del proyecto, después de correr main.py --stage final):
    streamlit run app.py
"""
import altair as alt
import numpy as np
import pandas as pd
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
CLF_SHORT = {"cnn1d": "CNN 1D", "fcn": "FCN-1D"}
BLUE, ORANGE = "#257de0", "#f47230"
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


def combo_name(encoder, d, classifier):
    return f"{ENC_NAMES[encoder]} d={d} + {CLF_SHORT[classifier]}"


@st.cache_data
def load_summary(dataset):
    """Resultados del Paso 8 ya guardados (la app no vuelve a evaluar TEST)."""
    path = RESULTS_DIR / dataset / "final_summary.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["Combinación"] = [combo_name(e, d, c) for e, d, c in
                         zip(df["encoder"], df["latent_dim"], df["classifier"])]
    df["Clasificador"] = df["classifier"].map(CLF_SHORT)
    df["inferior"] = df["test_macro_f1_mean"] - df["test_macro_f1_std"].fillna(0)
    df["superior"] = df["test_macro_f1_mean"] + df["test_macro_f1_std"].fillna(0)
    return df.sort_values("test_macro_f1_mean", ascending=False).reset_index(drop=True)


def comparison_chart(df, selected):
    """Barras horizontales ordenadas, con barra de error y la combinación elegida marcada."""
    order = df["Combinación"].tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("Combinación:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=[alt.Tooltip("Combinación:N"),
                 alt.Tooltip("test_macro_f1_mean:Q", title="Macro-F1 (media)", format=".3f"),
                 alt.Tooltip("test_macro_f1_std:Q", title="Desviación", format=".3f"),
                 alt.Tooltip("test_accuracy_mean:Q", title="Accuracy", format=".3f"),
                 alt.Tooltip("test_mse_mean:Q", title="MSE por píxel", format=".5f"),
                 alt.Tooltip("enc_time_s_mean:Q", title="Tiempo encoder (s)", format=".1f"),
                 alt.Tooltip("clf_params:Q", title="Parámetros clasificador", format=",")])
    bars = base.mark_bar(cornerRadiusEnd=4, height={"band": 0.7}).encode(
        x=alt.X("test_macro_f1_mean:Q", title="Macro-F1 TEST (media ± desv., 3 semillas)",
                scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Clasificador:N", title="Clasificador",
                        scale=alt.Scale(domain=list(CLF_SHORT.values()), range=[BLUE, ORANGE])),
        stroke=alt.condition(alt.datum["Combinación"] == selected, alt.value("#191919"),
                             alt.value(None)),
        strokeWidth=alt.condition(alt.datum["Combinación"] == selected, alt.value(2),
                                  alt.value(0)))
    errors = base.mark_rule(color="#191919").encode(x="inferior:Q", x2="superior:Q")
    labels = base.mark_text(align="left", dx=4, color="#666666").encode(
        x="superior:Q", text=alt.Text("test_macro_f1_mean:Q", format=".3f"))
    return (bars + errors + labels).properties(height=34 * len(df))


def ties_with_best(df):
    """Combinaciones cuyo intervalo media ± desv. se superpone con el de la mejor media."""
    best = df.iloc[0]
    others = df.iloc[1:]
    return best, others[others["superior"] >= best["inferior"]]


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

tab_rec, tab_grid, tab_cmp = st.tabs(["Reconocimiento", "Misma foto, todos los modelos",
                                      "Comparación de desempeño"])

# ------------------------------------------------------------------ pestaña 1
with tab_rec:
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

# ------------------------------------------------------------------ pestaña 2
with tab_grid:
    st.caption(f"La foto elegida arriba pasa por todos los modelos finales de la semilla {seed}. "
               "Solo se muestran predicciones: no se vuelve a evaluar TEST.")
    left, right = st.columns([1, 4])
    with left:
        st.image(x[0, 0].numpy(), clamp=True, width="stretch")
        st.write(f"**Real:** {label(real, names)}" if real is not None else "**Real:** desconocida")
    rows = {}
    for enc_g, d_g, clf_g, seed_g in runs:
        if seed_g != seed:
            continue
        ae_g, clf_model, mean_g, std_g = get_models(dataset, enc_g, d_g, clf_g, seed_g, n_classes)
        _, ids_g, probs_g = recognize(x, ae_g, clf_model, mean_g, std_g, top=1)
        mark = "" if real is None else ("✓ " if ids_g[0] == real else "✗ ")
        rows.setdefault(f"{ENC_NAMES[enc_g]} d={d_g}", {})[CLF_SHORT[clf_g]] = (
            f"{mark}{label(ids_g[0], names)} ({probs_g[0]:.2f})")
    order = [f"{ENC_NAMES[e]} d={dd}" for e in ENC_NAMES for dd in (32, 64)]
    grid = pd.DataFrame(rows).T.reindex([o for o in order if o in rows])
    grid = grid[[c for c in CLF_SHORT.values() if c in grid.columns]]

    def color_cell(value):
        if not isinstance(value, str) or real is None:
            return ""
        return "background-color: #e3f4e6" if value.startswith("✓") else "background-color: #fbe4e4"

    with right:
        st.dataframe(grid.style.map(color_cell), width="stretch")
        if real is not None:
            hits = grid.stack().str.startswith("✓")
            st.write(f"**{int(hits.sum())} de {len(hits)}** modelos aciertan esta foto. "
                     "Entre paréntesis: probabilidad de la predicción.")

# ------------------------------------------------------------------ pestaña 3
with tab_cmp:
    summary = load_summary(dataset)
    if summary is None:
        st.warning("Falta results/<base>/final_summary.csv: corre main.py --stage final.")
    else:
        selected = combo_name(encoder, d, classifier)
        st.caption("Resultados del Paso 8 guardados en final_summary.csv. "
                   f"La combinación elegida en la barra lateral ({selected}) va con borde oscuro.")
        st.altair_chart(comparison_chart(summary, selected), width="stretch")

        best, ties = ties_with_best(summary)
        st.subheader(f"Mejor media: {best['Combinación']}")
        c2, c3, c4 = st.columns(3)
        c2.metric("Macro-F1 TEST", f"{best['test_macro_f1_mean']:.3f} ± {best['test_macro_f1_std']:.3f}")
        c3.metric("Accuracy TEST", f"{best['test_accuracy_mean']:.3f}")
        c4.metric("MSE por píxel", f"{best['test_mse_mean']:.5f}")
        if len(ties):
            st.info("**Empata con:** " + ", ".join(ties["Combinación"]) +
                    ". Sus intervalos media ± desviación se superponen con el de la mejor, "
                    "así que con tres semillas no se puede afirmar que sea superior.")
        else:
            st.success("Ninguna otra combinación se superpone con su intervalo media ± desviación.")

        with st.expander("Tabla completa"):
            table = summary[["Combinación", "test_macro_f1_mean", "test_macro_f1_std",
                             "test_accuracy_mean", "test_mse_mean", "enc_time_s_mean",
                             "clf_time_s_mean", "enc_params", "clf_params"]].rename(columns={
                "test_macro_f1_mean": "Macro-F1", "test_macro_f1_std": "Desv.",
                "test_accuracy_mean": "Accuracy", "test_mse_mean": "MSE",
                "enc_time_s_mean": "Tiempo encoder (s)", "clf_time_s_mean": "Tiempo clasif. (s)",
                "enc_params": "Parám. encoder", "clf_params": "Parám. clasif."})
            st.dataframe(table.round(4), hide_index=True, width="stretch")