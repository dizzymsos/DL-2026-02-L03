"""Figuras para el informe 

Todas se guardan como PNG en results/<base>/figures/. Colores fijos por rol:
CNN 1D = azul, FCN = naranjo; TRAIN = azul, VAL = naranjo.
"""
import matplotlib

matplotlib.use("Agg")   # sin ventana: solo guarda archivos
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2 = "#c8c8c8", "#191919", "#666666"
CLF_COLORS = {"cnn1d": BLUE, "fcn": ORANGE}
CLF_NAMES = {"cnn1d": "CNN 1D propia", "fcn": "FCN-1D (tsai)"}
ENC_NAMES = {"cae": "CAE", "cvae": "CVAE", "caae": "CAAE"}

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.edgecolor": GRAY,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _line(ax, history, key, label, color):
    xs = [h["epoch"] for h in history if key in h]
    ys = [h[key] for h in history if key in h]
    ax.plot(xs, ys, color=color, linewidth=2, label=label)


def plot_encoder_curves(history, name, best_epoch, path):
    """Curvas por época: MSE TRAIN/VAL y, según el modelo, KL (CVAE) o D/adversarial (CAAE)."""
    extra = {"cvae": [("train_kl", "KL (TRAIN)", BLUE), ("val_kl", "KL (VAL)", ORANGE)],
             "caae": [("train_loss_D", "Pérdida de D", BLUE),
                      ("train_loss_adv", "Pérdida adversarial de E", ORANGE)]}.get(name)
    n = 2 if extra else 1
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.6), squeeze=False)
    ax = axes[0, 0]
    _line(ax, history, "train_mse", "TRAIN", BLUE)
    _line(ax, history, "val_mse", "VAL", ORANGE)
    ax.axvline(best_epoch, color=TEXT2, linestyle="--", linewidth=1)
    ax.text(best_epoch, ax.get_ylim()[1], f" mejor época {best_epoch}", color=TEXT2,
            va="top", fontsize=9)
    ax.set(title=f"{ENC_NAMES[name]}: reconstrucción", xlabel="Época", ylabel="MSE por píxel")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="best")
    if extra:
        ax = axes[0, 1]
        for key, label, color in extra:
            _line(ax, history, key, label, color)
        if name == "caae":   # referencia de equilibrio: D adivina al azar
            ax.axhline(2 * np.log(2), color=BLUE, linestyle=":", linewidth=1,
                       label="Equilibrio (D al azar)")
            ax.axhline(np.log(2), color=ORANGE, linestyle=":", linewidth=1)
        ax.set(title=f"{ENC_NAMES[name]}: " + ("divergencia KL" if name == "cvae" else "pérdidas adversariales"),
               xlabel="Época", ylabel="KL" if name == "cvae" else "BCE")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


@torch.no_grad()
def plot_reconstructions(model, images, path, title):
    """Fila superior: originales de TEST. Fila inferior: reconstrucción desde encode(x)."""
    model.eval()
    device = next(model.parameters()).device
    x = torch.as_tensor(images).to(device)
    x_hat = model.decode(model.encode(x)).cpu().numpy()
    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(1.3 * n, 2.9))
    for i in range(n):
        for row, img in enumerate((images[i, 0], x_hat[i, 0])):
            axes[row, i].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[row, i].axis("off")
    axes[0, 0].set_title("Original", loc="left", fontsize=9, color=TEXT2)
    axes[1, 0].set_title("Reconstrucción", loc="left", fontsize=9, color=TEXT2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(confusion, path, title):
    """Matriz de confusión de TEST (una tonalidad: más oscuro = más imágenes)."""
    cm = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.grid(False)
    ax.set(title=title, xlabel="Identidad predicha", ylabel="Identidad real")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Imágenes")
    fig.tight_layout()
    return _save(fig, path)


def plot_f1_bars(summary, path, title):
    """Macro-F1 de TEST (media ± desviación de 3 semillas) por encoder, d y clasificador."""
    groups = [(e, d) for e in ("cae", "cvae", "caae") for d in sorted(summary["latent_dim"].unique())
              if ((summary["encoder"] == e) & (summary["latent_dim"] == d)).any()]
    clfs = [c for c in ("cnn1d", "fcn") if c in set(summary["classifier"])]
    x = np.arange(len(groups))
    width = 0.8 / len(clfs)
    fig, ax = plt.subplots(figsize=(1.4 * len(groups) + 2, 4))
    for j, clf in enumerate(clfs):
        means, stds = [], []
        for e, d in groups:
            row = summary[(summary["encoder"] == e) & (summary["latent_dim"] == d)
                          & (summary["classifier"] == clf)]
            means.append(row["test_macro_f1_mean"].iloc[0] if len(row) else np.nan)
            stds.append(row["test_macro_f1_std"].iloc[0] if len(row) else np.nan)
        pos = x - 0.4 + width * (j + 0.5)
        ax.bar(pos, means, width * 0.92, color=CLF_COLORS[clf], label=CLF_NAMES[clf])
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        for p, m, sd in zip(pos, means, stds):
            if np.isnan(m):
                continue
            if m >= 0.12:   # barra alta: valor dentro, en blanco
                ax.text(p, 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=8, color="white")
            else:           # barra baja: valor sobre la barra de error, en gris
                ax.text(p, m + (0 if np.isnan(sd) else sd) + 0.015, f"{m:.2f}", ha="center",
                        va="bottom", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{ENC_NAMES[e]}\nd={d}" for e, d in groups])
    ax.set(ylim=(0, 1.05), ylabel="Macro-F1 TEST", title=title)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)   # la grilla queda detrás de las barras
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return _save(fig, path)


def plot_latent_2d(z, y, path, title, highlight=3):
    """Proyección PCA a 2D de los códigos (exploratoria; no demuestra separabilidad).

    Todas las identidades en gris; se destacan `highlight` identidades en color.
    """
    z = torch.as_tensor(z).float()
    z = z - z.mean(0)
    _, _, v = torch.pca_lowrank(z, q=2, center=False)
    p = (z @ v[:, :2]).numpy()
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(p[:, 0], p[:, 1], s=12, color=GRAY, label="Otras identidades")
    for ident, color in zip(np.unique(y)[:highlight], (BLUE, ORANGE, AQUA)):
        m = y == ident
        ax.scatter(p[m, 0], p[m, 1], s=40, color=color, edgecolor="white", linewidth=1,
                   label=f"Identidad {ident}")
    ax.set(title=title, xlabel="Componente principal 1", ylabel="Componente principal 2")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    return _save(fig, path)