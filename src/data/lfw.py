"""Carga de LFW con filtro de identidades, en gris y 64 x 64."""
import numpy as np
from sklearn.datasets import fetch_lfw_people

from src.config import DATASET_DIR, IMG_SIZE, LFW_CROP, LFW_MIN_FACES, LFW_RESIZE


def load_lfw(data_home=DATASET_DIR, min_faces=LFW_MIN_FACES,
             crop=LFW_CROP, resize=LFW_RESIZE):
    """Devuelve X [N, 1, 64, 64] float32 en [0, 1] e y [N] int64 (IDs 0..C-1).

    - Solo conserva identidades con al menos `min_faces` fotos.
    - `crop` recorta una región cuadrada de la foto de 250 x 250 y
      `resize` la reduce; con los valores de config queda en 64 x 64.
    La primera vez descarga la base en `data_home` (necesita Internet).
    """
    (r0, r1), (c0, c1) = crop
    lfw = fetch_lfw_people(
        data_home=str(data_home),
        funneled=True,              # versión alineada, la que muestra el PPT
        color=False,                # gris
        resize=resize,
        min_faces_per_person=min_faces,
        slice_=(slice(r0, r1), slice(c0, c1)),
    )
    X = lfw.images.astype("float32")[:, None, :, :]   # agrega el canal
    y = lfw.target.astype("int64")                    # sklearn ya numera 0..C-1

    assert X.shape[1:] == (1, IMG_SIZE, IMG_SIZE), (
        f"Forma {X.shape[1:]}: revisar LFW_CROP y LFW_RESIZE en config.py")
    assert 0 <= X.min() <= X.max() <= 1
    assert len(X) == len(y)
    return X, y


def describe_lfw(y):
    """Resumen para documentar el filtro en el README."""
    counts = np.bincount(y)
    return {"imagenes": int(len(y)), "identidades": int(len(counts)),
            "fotos_min": int(counts.min()), "fotos_max": int(counts.max())}


def lfw_names(data_home=DATASET_DIR, min_faces=LFW_MIN_FACES, crop=LFW_CROP, resize=LFW_RESIZE):
    """Nombres de las identidades en el mismo orden que los IDs de load_lfw (para la interfaz)."""
    (r0, r1), (c0, c1) = crop
    lfw = fetch_lfw_people(data_home=str(data_home), funneled=True, color=False, resize=resize,
                           min_faces_per_person=min_faces, slice_=(slice(r0, r1), slice(c0, c1)))
    return list(lfw.target_names)