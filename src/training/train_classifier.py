"""Entrenamiento de un clasificador sobre los códigos z

Cambios respecto al notebook: no usa variables globales, sirve para la CNN 1D
y la FCN, y recibe la semilla
"""
import copy
import time

import optuna
import torch
from torch import nn

from src.config import EPOCHS_CLF, PATIENCE
from src.evaluation import macro_f1, predict
from src.features import make_code_loader
from src.models import build_classifier
from src.utils import set_seed


def fit_classifier(name, config, codes, n_classes, device, seed,
                   trial=None, max_epochs=EPOCHS_CLF, patience=PATIENCE):
    """Entrena `name` ('cnn1d' o 'fcn') con la configuración de un trial.

    - codes: dict con codes["train"] y codes["val"], cada uno {"z": [N, d], "y": [N]}
    - Selecciona por macro-F1 de VAL y restaura el mejor estado.
    - Si recibe un trial de Optuna, reporta el macro-F1 de VAL en cada época
      para que el MedianPruner pueda detenerlo.
    Devuelve (modelo, info) con best_f1, best_epoch, history y train_time_s.
    """
    set_seed(seed)
    z_train, y_train = codes["train"]["z"], codes["train"]["y"]
    z_val, y_val = codes["val"]["z"], codes["val"]["y"]
    latent_dim = z_train.shape[1]

    model = build_classifier(name, latent_dim, n_classes, config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"],
                            weight_decay=config["weight_decay"])
    # Loader nuevo en cada llamada: así cada entrenamiento es reproducible
    loader = make_code_loader(z_train, y_train, config["batch_size"], shuffle=True, seed=seed)

    history = []
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0
    start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        total_loss, n = 0.0, 0
        for z, y in loader:
            z, y = z.to(device), y.to(device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(z), y)   # logits + CrossEntropy
            loss.backward()
            opt.step()
            total_loss += loss.item() * z.size(0)
            n += z.size(0)

        score = macro_f1(y_val, predict(model, z_val, device), n_classes)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / n, "val_macro_f1": score})

        if score > best_f1:
            best_f1, best_epoch, stale = score, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1

        if trial is not None:
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if stale >= patience:     # diez épocas sin mejorar VAL
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, {"best_f1": best_f1, "best_epoch": best_epoch, "history": history,
                   "train_time_s": time.perf_counter() - start}