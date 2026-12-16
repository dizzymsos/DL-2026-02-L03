| Módulo | Ya cubierto por el notebook (solo adaptar a funciones) | Desde cero |
|---|---|---|
| `config.py` | Semilla, `LATENT_DIM`, `BATCH_SIZE`, épocas y `PATIENCE` (bloque 2) | Semillas 42/123/2026, d ∈ {32, 64}, 10 trials y espacio de búsqueda de la FCN |
| `utils.py` | Fijar semillas y device (bloque 2); guardar y cargar checkpoint (bloques 18–19) | — |
| `data/` | Carga de Olivetti, particiones 60/15/25 con sus `assert` y `loader()` (bloques 3 y 5) | **LFW** completo: filtro de identidades, 64×64 en gris y documentación |
| `models/` | `Encoder`, `Decoder` y `CAE` (bloques 6–7); `LatentCNN1D` (bloque 15) | **CVAE** (A10–A12), **CAAE + discriminador** (A13–A16), wrapper de la **FCN** con ancho w y `ModelFactory` |
| `training/` | `reconstruction_epoch` + early stopping del CAE (bloques 10–11); `fit_classifier` (15.2); `objective` y study de Optuna para la CNN 1D (15.3–15.4) | Pasos por lote del **CVAE** (rec + β·KL) y del **CAAE** (3 fases); `objective` de la **FCN**; nombre del study por base/encoder/d/clasificador |
| `features.py` | `extract_codes` + normalización con TRAIN (bloques 13–14) | Solo que con el CVAE use `mu` |
| `evaluation/` | `confusion_counts`, `macro_f1` (15.1); accuracy y MSE de TEST (bloque 16); n° de parámetros (bloque 8) y tiempo (bloque 11) | MSE por píxel del CVAE reportado aparte de su pérdida; registro de la KL y de las pérdidas de D y adversarial |
| `reporting/` | Curvas train/val, paneles original/reconstrucción y matriz de confusión (bloques 12 y 16) | **Tablas media ± desv.** de las 3 semillas, comparación de calidad y costo, visualización 2D de z, curvas de la KL y del CAAE |
| `experiment.py` | — | **Todo**: recorrer base × encoder × d × clasificador, búsqueda → semillas finales → TEST una sola vez |
| `main.py` | — | **Todo**: argumentos de línea de comandos |
| `app.py` | Lógica de inferencia foto → z → ID (bloques 17 y 19) | **La interfaz**: elegir base, encoder y clasificador, mostrar real, predicción y reconstrucción |
| `environment.yml`, `README.md` | — | Todo |

