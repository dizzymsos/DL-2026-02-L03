"""Entrenamiento de un autoencoder con parada temprana.

Mismo loop para CAE, CVAE y CAAE: solo cambia el paso por lote (encoder_steps.py).
La parada temprana usa el MSE de reconstrucción en VAL y se restaura el mejor estado.
"""
import copy
import time

from src.config import BETA_KL, EPOCHS_AE, LAMBDA_ADV, LR_ADV, LR_AE, MIN_DELTA_AE, PATIENCE
from src.training.encoder_steps import TRAIN_STEPS, evaluate_reconstruction, make_optimizers


def train_autoencoder(model, name, train_loader, val_loader, device,
                      epochs=EPOCHS_AE, lr=LR_AE, patience=PATIENCE,
                      min_delta=MIN_DELTA_AE, beta=BETA_KL, lambda_adv=LAMBDA_ADV,
                      lr_adv=LR_ADV, verbose=True):
    """Entrena `model` ('cae', 'cvae' o 'caae') y lo deja con su mejor estado de VAL.

    Devuelve un diccionario con:
      history: lista con las métricas de TRAIN y VAL por época
      best_epoch, best_val_mse, train_time_s y la configuración usada
    """
    if name not in TRAIN_STEPS:
        raise ValueError(f"Encoder desconocido: {name}")
    cfg = {"beta": beta, "lambda_adv": lambda_adv}
    step = TRAIN_STEPS[name]
    model.to(device)
    optimizers = make_optimizers(model, name, lr, lr_adv)

    history = []
    best_mse, best_epoch, best_state, wait = float("inf"), 0, None, 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # ---- TRAIN: promedio de las métricas de cada lote, ponderado por su tamaño
        model.train()
        totals, n = {}, 0
        for x, _ in train_loader:            # la identidad no se usa
            x = x.to(device)
            for k, v in step(model, x, optimizers, cfg).items():
                totals[k] = totals.get(k, 0.0) + v * x.size(0)
            n += x.size(0)
        train_metrics = {k: v / n for k, v in totals.items()}

        # ---- VAL: sin gradientes
        val_metrics = evaluate_reconstruction(model, name, val_loader, device, cfg)
        history.append({"epoch": epoch,
                        **{f"train_{k}": v for k, v in train_metrics.items()},
                        **{f"val_{k}": v for k, v in val_metrics.items()}})

        # ---- Parada temprana con el MSE de VAL
        if val_metrics["mse"] < best_mse - min_delta:
            best_mse, best_epoch, wait = val_metrics["mse"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if verbose:
            extra = "  ".join(f"{k}={v:.4f}" for k, v in train_metrics.items() if k not in ("loss", "mse"))
            print(f"[{name}] época {epoch:02d}  train_mse={train_metrics['mse']:.5f}  "
                  f"val_mse={val_metrics['mse']:.5f}  {extra}")
        if wait >= patience:
            if verbose:
                print(f"[{name}] parada temprana en la época {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    return {
        "history": history,
        "best_epoch": best_epoch,
        "best_val_mse": best_mse,
        "train_time_s": time.perf_counter() - start,
        "config": {"encoder": name, "latent_dim": model.latent_dim, "lr": lr,
                   "epochs": epochs, "patience": patience, "beta": beta,
                   "lambda_adv": lambda_adv,"lr_adv":lr_adv,
                   "batch_size": train_loader.batch_size},
    }


