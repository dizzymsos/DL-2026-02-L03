# DL-2026-02-L03: Codificación y reconocimiento de rostros

Laboratorio 03 de Deep Learning (UCN, 2026-02, Dr. Juan Bekios Calfa).

**Integrantes:** Alejandra León y Michelle Olivares

Un autoencoder convolucional (CAE, CVAE o CAAE) comprime cada rostro de 64 × 64 en un
código z de dimensión d ∈ {32, 64}. Con el encoder congelado, una CNN 1D propia y la
FCN-1D de `tsai` reconocen la identidad a partir de z. Se evalúa en Olivetti (fotos
controladas) y en un subconjunto de LFW (fotos no controladas).

```
foto [B,1,64,64] → encoder congelado → z [B,d] → normalización (TRAIN) → [B,1,d] → CNN 1D / FCN-1D → identidad
```

## Estructura

```text
DL-2026-02-L03/
|-- main.py                  # CLI: etapas search, final, report o all
|-- app.py                   # interfaz web (Streamlit)
|-- src/
|   |-- config.py            # semillas, presupuesto, espacios de búsqueda y decisiones fijas
|   |-- utils.py             # semillas, dispositivo, parámetros, checkpoints y equipo
|   |-- experiment.py        # ExperimentRunner: Pasos 1-8 del enunciado
|   |-- features.py          # encoder congelado → z, normalización solo con TRAIN
|   |-- data/                # Olivetti, LFW (filtro y recorte), particiones y DataLoaders
|   |-- models/              # CAE, CVAE, CAAE, CNN 1D propia, FCN-1D y ModelFactory
|   |-- training/            # pasos por lote de cada encoder, parada temprana, clasificador y Optuna
|   |-- evaluation/          # macro-F1, accuracy y matriz de confusión (sin sklearn)
|   `-- reporting/           # figuras y tablas
|-- results/                 # salidas de main.py (ver "Salidas")
|-- dataset/                 # datos descargados por sklearn (no versionados)
|-- environment.yml
`-- README.md
```

## Instalación

```bash
conda env create -f environment.yml
conda activate dl-lab3
```

- `fastdownload` está fijado en 0.0.8: la versión 0.0.9 (dependencia de `tsai`) falla en Windows.
- Las bases se descargan solas la primera vez en `dataset/` (se necesita Internet; LFW pesa ~200 MB).

## Uso

```bash
# Pasos 1-7: entrenar encoders (semilla 42), extraer z y buscar hiperparámetros con Optuna (solo VAL)
python main.py --dataset olivetti --stage search

# Paso 8: hiperparámetros fijos, semillas 42, 123 y 2026, y TEST una sola vez por corrida
python main.py --dataset olivetti --stage final

# Figuras y tablas a partir de lo guardado (no entrena)
python main.py --dataset olivetti --stage report

# Las tres etapas seguidas
python main.py --dataset lfw --stage all
```

Opciones: `--encoders cae cvae caae`, `--dims 32 64`, `--classifiers cnn1d fcn`, `--quiet`.
`--epochs-ae` y `--trials` existen solo para pruebas rápidas.

Si una corrida se corta, basta con relanzar el mismo comando: los encoders, los estudios de
Optuna y las corridas finales que ya existen se cargan en vez de repetirse.

### Interfaz web

```bash
streamlit run app.py
```

Permite elegir base, codificador, d, clasificador y semilla. Una foto de TEST (o una subida
por el usuario) pasa por el encoder; su z se normaliza con las estadísticas de TRAIN y se
clasifica. Muestra la identidad real, la predicción (con una foto de TRAIN de esa identidad),
la reconstrucción y las cinco identidades más probables. Requiere haber corrido `--stage final`.

## Datos y protocolo

| | Olivetti | LFW |
|---|---|---|
| Origen | `fetch_olivetti_faces` (sklearn) | `fetch_lfw_people`, versión *funneled* |
| Imágenes / identidades | 400 / 40 (10 por persona) | 4324 / 158 (10 a 530 por persona) |
| Preprocesamiento | 64 × 64 gris en [0, 1] | recorte 128 × 128 → 64 × 64 gris en [0, 1] |
| TRAIN / VAL / TEST | 240 / 60 / 100 | 2594 / 649 / 1081 |

- **Particiones:** estratificadas por identidad, 25 % TEST y luego 20 % del resto para VAL
  (~60/15/25), semilla 42. Se guardan en `results/splits/` antes de entrenar y son las mismas
  para todos los métodos y semillas. Se verifica que no compartan índices y que las tres
  contengan todas las identidades.
- **Filtro de LFW:** se conservan las identidades con al menos 10 fotos
  (`LFW_MIN_FACES = 10`). Con 5, 7, 10, 15 y 20 quedan 423, 256, 158, 96 y 62 personas;
  10 conserva muchas identidades y deja a cada una con ~6 fotos en TRAIN, 1-2 en VAL y 2-3 en TEST.
- **Encoders:** 3 convoluciones (64 → 32 → 16 → 8) y proyección a d; decoder simétrico con
  `ConvTranspose2d` y sigmoide. Adam (lr 1e-3), lotes de 32, hasta 100 épocas, parada temprana
  con el MSE de reconstrucción en VAL (paciencia 10) y restauración del mejor estado.
  - **CVAE:** cabezas `mu` y `logvar`, reparametrización y pérdida reconstrucción + β·KL
    (suma por píxel y dimensión, β = 0,1). Para reconocer se usa `mu`.
  - **CAAE:** discriminador latente MLP (d → 64 → 1) contra el prior N(0, I) y tres
    actualizaciones por lote (reconstrucción E+G, discriminador, adversarial de E).
- **Códigos:** encoder congelado (`eval` y sin gradientes); cada coordenada de z se estandariza
  con la media y la desviación de TRAIN.
- **Clasificadores:** se entrenan sobre los mismos z, con AdamW y CrossEntropy, hasta 50 épocas,
  seleccionando por macro-F1 de VAL (paciencia 10).
- **Optuna:** un estudio por base × encoder × d × clasificador, 10 trials, `TPESampler`
  (semilla 42, 3 trials iniciales) y `MedianPruner` (3 trials, 10 épocas, revisión cada 5).
  Objetivo: macro-F1 de VAL. Estudios en `results/optuna.db`.
- **Paso 8:** por semilla se entrena un encoder nuevo, compartido por ambos clasificadores;
  TEST se evalúa una sola vez por corrida. Se reporta media ± desviación de las tres semillas.

## Decisiones del equipo

| Decisión | Valor | Justificación |
|---|---|---|
| CNN 1D propia | Conv1d(1→c)+BN+ReLU → Conv1d(c→2c)+BN+ReLU → Conv1d 1×1 (2c→8)+ReLU → Flatten → Dropout → Linear | BatchNorm estabiliza el entrenamiento; la conv 1×1 comprime canales en cada coordenada sin mezclar posiciones y reduce 5-7 veces los parámetros respecto al ejemplo del notebook. Flatten conserva la posición de cada coordenada de z |
| Espacio CNN 1D | lr [1e-4, 3e-3] log, weight decay [1e-6, 1e-3] log, lote {16, 32}, c {16, 32}, kernel {3, 5}, dropout {0, 0,2, 0,4} | Enunciado |
| Espacio FCN-1D | mismos lr, weight decay y lote; ancho w ∈ {16, 32} con capas [w, 2w, w]; kernels 7-5-3 fijos | Enunciado |
| Épocas de los encoders | 100 (tope) | Con 30 épocas el MSE de VAL seguía bajando; la parada temprana decide el final |
| β del CVAE | 0,1 | Valor del enunciado; en Olivetti la KL sube y se estabiliza (~40), sin colapso del código al prior |
| CAAE | `LAMBDA_ADV = 1.0`, `LR_ADV = 1e-4` (lr de D y del paso adversarial de E) | Con optimizadores Adam separados, el tamaño del paso casi no depende de λ: λ = 0,001 a 1 daba el mismo daño a la reconstrucción. La fuerza adversarial se calibró con el lr: con 1e-3 el MSE de VAL se duplicaba y se volvía inestable; con 1e-5 a 1e-4 queda igual que sin término adversarial (~0,0052 en Olivetti, 3 semillas). Se eligió el mayor que no daña la reconstrucción |

## Resultados

Macro-F1 de TEST (media ± desviación, semillas 42, 123 y 2026). Equipo: NVIDIA RTX A5000,
Linux, PyTorch 2.15 (CUDA). Tablas completas, con accuracy, MSE, tiempos y parámetros, en
`results/<base>/tabla_resultados.md`.

| Encoder | d | Olivetti CNN 1D | Olivetti FCN-1D | LFW CNN 1D | LFW FCN-1D |
|---|---|---|---|---|---|
| CAE | 32 | 0,914 ± 0,015 | 0,737 ± 0,055 | 0,177 ± 0,014 | 0,047 ± 0,005 |
| CAE | 64 | 0,905 ± 0,026 | 0,593 ± 0,054 | **0,251 ± 0,004** | 0,022 ± 0,006 |
| CVAE | 32 | 0,922 ± 0,034 | 0,750 ± 0,006 | 0,182 ± 0,017 | 0,044 ± 0,015 |
| CVAE | 64 | 0,930 ± 0,027 | 0,651 ± 0,063 | 0,230 ± 0,008 | 0,006 ± 0,007 |
| CAAE | 32 | 0,906 ± 0,010 | 0,720 ± 0,026 | 0,176 ± 0,016 | 0,047 ± 0,003 |
| CAAE | 64 | **0,935 ± 0,003** | 0,627 ± 0,096 | 0,200 ± 0,020 | 0,014 ± 0,003 |

MSE por píxel en TEST: Olivetti 0,0045-0,0049; LFW 0,0057-0,0061 (d = 64) y 0,0079-0,0082 (d = 32).

**Hallazgos principales**

- **La CNN 1D propia supera a la FCN-1D en todas las combinaciones.** La FCN termina en un
  promedio global que descarta la posición de cada coordenada de z; empeora con d = 64, es
  inestable entre semillas y en LFW queda cerca del azar (accuracy ≈ proporción de la clase
  mayoritaria).
- **Olivetti:** los tres encoders quedan entre 0,905 y 0,935 con la CNN 1D, con diferencias
  del orden de la variación entre semillas. Una corrida en CPU dio otro orden (CVAE d = 64:
  0,960 ± 0,007), por lo que con 100 imágenes de TEST no se puede afirmar que un encoder sea mejor.
- **LFW:** el reconocimiento es mucho más difícil (azar ≈ 0,006). d = 64 supera claramente a
  d = 32, y con d = 64 el orden CAE > CVAE > CAAE supera la variación entre semillas.
- **Reconstruir bien no garantiza reconocer bien.** Los tres encoders reconstruyen casi igual;
  en LFW, una regresión logística sobre los mismos z rinde como la CNN 1D (VAL: 0,19-0,26) y
  PCA sobre píxeles con 64 componentes alcanza 0,27: el límite está en los códigos, que
  capturan sobre todo iluminación, pose y fondo.
- **Costo de los encoders:** a igual d tienen los mismos parámetros para reconocer (154 400 con
  d = 32 y 285 504 con d = 64; el decoder y el discriminador no se usan al reconocer). Tiempo:
  CAE < CVAE < CAAE (Olivetti ~3, ~4 y ~6 s; LFW ~11, ~15-20 y ~20-24 s).

## Salidas

| Ruta | Contenido |
|---|---|
| `results/splits/` | índices TRAIN, VAL y TEST por base |
| `results/<base>/encoders/` | pesos, historial por época, tiempo y parámetros de cada encoder × d × semilla |
| `results/<base>/codes/` | z normalizados, media y desviación de TRAIN e índices |
| `results/<base>/search/`, `search_summary.csv` | mejores hiperparámetros y macro-F1 de VAL de cada estudio |
| `results/optuna.db`, `results/optuna/` | estudios de Optuna, checkpoint por trial y CSV de trials |
| `results/<base>/final/` | clasificadores finales, matrices de confusión y `runs.csv` (una fila por corrida) |
| `results/<base>/final_summary.csv`, `tabla_resultados.md` | media ± desviación de las tres semillas |
| `results/<base>/figures/` | curvas por época (MSE, KL, pérdidas de D y adversarial), reconstrucciones, matrices de confusión, proyección PCA 2D de z (exploratoria) y barras de macro-F1 |

## Reproducibilidad y limitaciones

- Semillas fijas para particiones, inicialización, orden de los lotes y Optuna. Los DataLoaders
  con barajado se crean de nuevo en cada entrenamiento para que la semilla los controle.
- Los resultados oficiales se obtuvieron en GPU sin forzar algoritmos deterministas de cuDNN:
  repetir la corrida puede variar levemente. CPU y GPU no dan resultados idénticos.
- El presupuesto de la FCN-1D (50 épocas) es el del enunciado; su mejor época suele quedar cerca
  del tope.
- Con `LR_ADV = 1e-4` la regularización adversarial del CAAE es débil: el discriminador termina
  distinguiendo los códigos del prior (pérdida de D ≈ 0,8-1,0, bajo el equilibrio 1,39).