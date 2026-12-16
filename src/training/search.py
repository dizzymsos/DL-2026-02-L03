"""Búsqueda de hiperparámetros con Optuna

- TPESampler con semilla fija y 3 trials aleatorios iniciales.
- MedianPruner: se activa tras 3 trials y 10 épocas; revisa cada 5 épocas.
- Objetivo: maximizar el macro-F1 de VAL. TEST no se consulta.
- Un estudio por base, encoder, dimensión y clasificador, guardado en SQLite.
"""
import hashlib
from pathlib import Path

import optuna
import torch

from src.config import (N_TRIALS, OPTUNA_DB, PRUNER_INTERVAL_STEPS, PRUNER_STARTUP_TRIALS,
                        PRUNER_WARMUP_STEPS, RESULTS_DIR, SAMPLER_STARTUP_TRIALS,
                        SEARCH_SPACES, SEED, study_name)
from src.training.train_classifier import fit_classifier
from src.utils import save_checkpoint

FINISHED = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def suggest_config(trial, classifier):
    """Hiperparámetros de un trial según el espacio del clasificador"""
    space = SEARCH_SPACES[classifier]
    config = {
        "lr": trial.suggest_float("lr", *space["lr"], log=True),
        "weight_decay": trial.suggest_float("weight_decay", *space["weight_decay"], log=True),
        "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
    }
    if classifier == "cnn1d":
        config["channels"] = trial.suggest_categorical("channels", space["channels"])
        config["kernel"] = trial.suggest_categorical("kernel", space["kernel"])
        config["dropout"] = trial.suggest_categorical("dropout", space["dropout"])
    elif classifier == "fcn":
        config["width"] = trial.suggest_categorical("width", space["width"])
    return config


def codes_fingerprint(codes):
    """Huella de los z de TRAIN: si el encoder cambia, el estudio es otro"""
    return hashlib.sha256(codes["train"]["z"].numpy().tobytes()).hexdigest()[:10]


def run_search(dataset, encoder, latent_dim, classifier, codes, n_classes, device,
               n_trials=N_TRIALS, seed=SEED, storage=OPTUNA_DB, verbose=True):
    """Ejecuta (o retoma) el estudio y devuelve el mejor trial completado.

    Si el estudio ya existe en la base SQLite, solo corre los trials que falten.
    Guarda un checkpoint por trial y el CSV con todos los trials.
    """
    fingerprint = codes_fingerprint(codes)
    name = f"{study_name(dataset, encoder, latent_dim, classifier)}_{fingerprint}"
    out_dir = RESULTS_DIR / "optuna" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    if not verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", study_name=name, storage=storage, load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=SAMPLER_STARTUP_TRIALS),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=PRUNER_STARTUP_TRIALS,
                                           n_warmup_steps=PRUNER_WARMUP_STEPS,
                                           interval_steps=PRUNER_INTERVAL_STEPS))

    def objective(trial):
        config = suggest_config(trial, classifier)
        model, info = fit_classifier(classifier, config, codes, n_classes, device,
                                     seed=seed, trial=trial)
        path = out_dir / f"trial_{trial.number}.pt"
        save_checkpoint(path, weights=model.state_dict(), config=config,
                        best_epoch=info["best_epoch"], best_f1=info["best_f1"], seed=seed)
        trial.set_user_attr("checkpoint", str(path))
        trial.set_user_attr("best_epoch", info["best_epoch"])
        trial.set_user_attr("seed", seed)
        trial.set_user_attr("train_time_s", info["train_time_s"])
        return info["best_f1"]

    done = sum(t.state in FINISHED for t in study.trials)
    remaining = max(0, n_trials - done)
    study.optimize(objective, n_trials=remaining, n_jobs=1)   # un entrenamiento a la vez

    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False)
    best = study.best_trial
    states = [t.state for t in study.trials]
    return {
        "study_name": name,
        "best_params": best.params,
        "best_value": best.value,
        "best_epoch": best.user_attrs["best_epoch"],
        "checkpoint": best.user_attrs["checkpoint"],
        "n_complete": states.count(optuna.trial.TrialState.COMPLETE),
        "n_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "out_dir": str(out_dir),
    }