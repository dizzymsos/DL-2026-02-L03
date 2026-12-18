"""Orquestación del experimento completo (PPT, Pasos 1-8).

Etapa "search" (Pasos 1-7), con semilla 42:
    encoder x d: entrenar encoder -> códigos TRAIN/VAL -> Optuna por clasificador
Etapa "final" (Paso 8), con semillas 42, 123 y 2026 e hiperparámetros fijos:
    encoder x d x semilla: entrenar encoder -> códigos TRAIN/VAL/TEST
        -> cada clasificador con sus best_params -> TEST una sola vez

Etapa "report": figuras y tablas a partir de lo guardado (no entrena nada).

Todo se guarda en results/<base>/. Si un encoder o una corrida final ya
existen, se reutilizan: el experimento se puede cortar y retomar.
"""
import json

import pandas as pd

from src.config import (CLASSIFIERS, ENCODERS, EPOCHS_AE, FINAL_SEEDS, LATENT_DIMS,
                        N_TRIALS, RESULTS_DIR, SEED)
from src.data import get_splits, load_dataset, make_loader
from src.evaluation import classification_report
from src.features import prepare_codes, save_codes
from src.models import build_autoencoder
from src.reporting import (plot_confusion, plot_encoder_curves, plot_f1_bars, plot_latent_2d,
                           plot_reconstructions, results_table, to_markdown)
from src.training import (evaluate_reconstruction, fit_classifier, run_search,
                          train_autoencoder)
from src.utils import (count_parameters, device_info, load_checkpoint, save_checkpoint,
                       set_seed)

RUN_KEYS = ["dataset", "encoder", "latent_dim", "classifier", "seed"]
DATASET_TITLES = {"olivetti": "Olivetti", "lfw": "LFW"}

def encoder_parameter_count(model):
    """Parámetros que usa encode(x) para reconocer (sin decoder ni discriminador)."""
    head = model.to_mu if hasattr(model, "to_mu") else model.to_z
    return count_parameters(model.features) + count_parameters(head)


class ExperimentRunner:
    def __init__(self, dataset, device, encoders=ENCODERS, latent_dims=LATENT_DIMS,
                 classifiers=CLASSIFIERS, epochs_ae=EPOCHS_AE, n_trials=N_TRIALS,
                 verbose=True):
        self.dataset = dataset
        self.device = device
        self.encoders, self.latent_dims, self.classifiers = encoders, latent_dims, classifiers
        self.epochs_ae, self.n_trials, self.verbose = epochs_ae, n_trials, verbose
        self.out = RESULTS_DIR / dataset
        self.equipo = device_info(device)

        # Paso 1: datos y particiones fijas (las mismas para todo el experimento)
        self.X, self.y = load_dataset(dataset)
        self.splits = get_splits(self.y, RESULTS_DIR / "splits" / f"{dataset}_splits.npz")
        self.n_classes = int(self.y.max()) + 1
        self.log(f"{dataset}: {len(self.y)} imágenes, {self.n_classes} identidades, "
                 + ", ".join(f"{k} {len(v)}" for k, v in self.splits.items()))
        self.log(f"Equipo: {self.equipo}")

    def log(self, msg):
        if self.verbose:
            print(msg, flush=True)

    # ------------------------------------------------------------ encoders
    def get_encoder(self, name, d, seed):
        """Entrena el encoder con esa semilla, o lo carga si ya existe (Paso 2)."""
        path = self.out / "encoders" / f"{name}_d{d}_s{seed}.pt"
        model = build_autoencoder(name, d).to(self.device)
        if path.exists():
            ckpt = load_checkpoint(path, self.device)
            model.load_state_dict(ckpt["weights"])
            model.eval()
            self.log(f"  encoder {name} d={d} s={seed}: cargado ({path.name})")
            return model, ckpt["info"]

        self.log(f"  encoder {name} d={d} s={seed}: entrenando...")
        set_seed(seed)
        model = build_autoencoder(name, d).to(self.device)   # pesos iniciales según la semilla
        train_loader = make_loader(self.X, self.y, self.splits["train"], shuffle=True, seed=seed)
        val_loader = make_loader(self.X, self.y, self.splits["val"])
        result = train_autoencoder(model, name, train_loader, val_loader, self.device,
                                   epochs=self.epochs_ae, verbose=False)
        info = {
            "best_epoch": result["best_epoch"],
            "best_val_mse": result["best_val_mse"],
            "train_time_s": result["train_time_s"],
            "n_params_total": count_parameters(model),
            "n_params_encoder": encoder_parameter_count(model),
            "config": result["config"],
            "equipo": self.equipo,
        }
        save_checkpoint(path, weights=model.state_dict(), info=info, history=result["history"])
        self.log(f"    mejor época {info['best_epoch']}, val_mse {info['best_val_mse']:.5f}, "
                 f"{info['train_time_s']:.1f} s")
        return model, info

    def get_codes(self, model, name, d, seed, splits=("train", "val")):
        """Paso 3: encoder congelado -> z normalizados con TRAIN."""
        loaders = {k: make_loader(self.X, self.y, self.splits[k]) for k in splits}
        codes, mean, std = prepare_codes(model, loaders, self.device)
        save_codes(self.out / "codes" / f"{name}_d{d}_s{seed}.pt", codes, mean, std,
                   indices={k: self.splits[k] for k in splits})
        return codes

    # ------------------------------------------------------------ Pasos 1-7
    def search_path(self, name, d, clf):
        return self.out / "search" / f"{name}_d{d}_{clf}.json"

    def run_search(self):
        """Búsqueda con semilla 42. No usa TEST."""
        for name in self.encoders:
            for d in self.latent_dims:
                model, _ = self.get_encoder(name, d, SEED)
                codes = self.get_codes(model, name, d, SEED)
                for clf in self.classifiers:
                    self.log(f"  Optuna {name} d={d} {clf}...")
                    r = run_search(self.dataset, name, d, clf, codes, self.n_classes,
                                   self.device, n_trials=self.n_trials, verbose=False)
                    path = self.search_path(name, d, clf)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(r, indent=2))
                    self.log(f"    macro-F1 VAL {r['best_value']:.3f} (época {r['best_epoch']}), "
                             f"{r['n_complete']} completos, {r['n_pruned']} podados")
        self.log(self.search_summary().to_string(index=False))

    def search_summary(self):
        """Tabla con el mejor macro-F1 de VAL de cada estudio."""
        rows = []
        for name in self.encoders:
            for d in self.latent_dims:
                for clf in self.classifiers:
                    path = self.search_path(name, d, clf)
                    if path.exists():
                        r = json.loads(path.read_text())
                        rows.append({"encoder": name, "latent_dim": d, "classifier": clf,
                                     "val_macro_f1": round(r["best_value"], 4),
                                     "best_epoch": r["best_epoch"], **r["best_params"]})
        table = pd.DataFrame(rows)
        table.to_csv(self.out / "search_summary.csv", index=False)
        return table

    # ------------------------------------------------------------ Paso 8
    def run_final(self):
        """Hiperparámetros fijos, tres semillas y TEST una vez por corrida."""
        runs_path = self.out / "final" / "runs.csv"
        runs = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame(columns=RUN_KEYS)
        done = {tuple(r) for r in runs[RUN_KEYS].astype(str).values}
        best = {}
        for name in self.encoders:
            for d in self.latent_dims:
                for clf in self.classifiers:
                    path = self.search_path(name, d, clf)
                    if not path.exists():
                        raise FileNotFoundError(f"Falta la búsqueda {path.name}: correr --stage search")
                    best[(name, d, clf)] = json.loads(path.read_text())

        for name in self.encoders:
            for d in self.latent_dims:
                for seed in FINAL_SEEDS:
                    pending = [c for c in self.classifiers
                               if (self.dataset, name, str(d), c, str(seed)) not in done]
                    if not pending:
                        continue
                    model, enc_info = self.get_encoder(name, d, seed)
                    codes = self.get_codes(model, name, d, seed, splits=("train", "val", "test"))
                    test_loader = make_loader(self.X, self.y, self.splits["test"])
                    test_mse = evaluate_reconstruction(model, name, test_loader, self.device,
                                                       enc_info["config"])["mse"]
                    for clf in pending:
                        config = best[(name, d, clf)]["best_params"]
                        net, info = fit_classifier(clf, config, codes, self.n_classes,
                                                   self.device, seed=seed)
                        test = classification_report(net, codes["test"]["z"], codes["test"]["y"],
                                                     self.n_classes, self.device)
                        save_checkpoint(self.out / "final" / f"{name}_d{d}_{clf}_s{seed}.pt",
                                        weights=net.state_dict(), config=config,
                                        best_epoch=info["best_epoch"],
                                        confusion=test["confusion"], history=info["history"])
                        row = {"dataset": self.dataset, "encoder": name, "latent_dim": d,
                               "classifier": clf, "seed": seed,
                               "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
                               "test_mse": test_mse, "val_macro_f1": info["best_f1"],
                               "clf_best_epoch": info["best_epoch"],
                               "enc_best_epoch": enc_info["best_epoch"],
                               "enc_time_s": enc_info["train_time_s"],
                               "clf_time_s": info["train_time_s"],
                               "enc_params": enc_info["n_params_encoder"],
                               "clf_params": count_parameters(net),
                               "equipo": self.equipo}
                        runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
                        runs_path.parent.mkdir(parents=True, exist_ok=True)
                        runs.to_csv(runs_path, index=False)   # se guarda tras cada corrida
                        self.log(f"    {clf} s={seed}: TEST macro-F1 {test['macro_f1']:.3f}, "
                                 f"accuracy {test['accuracy']:.3f}")
        summary = self.final_summary(runs)
        self.log(summary.to_string(index=False))
        return summary

    def final_summary(self, runs):
        """Media y desviación de las tres semillas por base, encoder, d y clasificador."""
        metrics = ["test_macro_f1", "test_accuracy", "test_mse", "enc_time_s", "clf_time_s"]
        runs = runs.copy()
        runs[metrics] = runs[metrics].astype(float)
        grouped = runs.groupby(["encoder", "latent_dim", "classifier"])
        table = grouped[metrics].agg(["mean", "std"])
        table.columns = [f"{m}_{s}" for m, s in table.columns]
        table["n_seeds"] = grouped.size()
        table["enc_params"] = grouped["enc_params"].first()
        table["clf_params"] = grouped["clf_params"].first()
        table = table.reset_index()
        table.to_csv(self.out / "final_summary.csv", index=False)
        return table

    # ------------------------------------------------------------ figuras y tablas
    def run_report(self, n_images=8):
        """Figuras (semilla 42) y tabla final a partir de lo ya guardado. No entrena."""
        fig_dir = self.out / "figures"
        test_idx = self.splits["test"][:n_images]
        for name in self.encoders:
            for d in self.latent_dims:
                path = self.out / "encoders" / f"{name}_d{d}_s{SEED}.pt"
                if not path.exists():
                    continue
                ckpt = load_checkpoint(path, self.device)
                model = build_autoencoder(name, d).to(self.device)
                model.load_state_dict(ckpt["weights"])
                tag = f"{name}_d{d}"
                plot_encoder_curves(ckpt["history"], name, ckpt["info"]["best_epoch"],
                                    fig_dir / f"curvas_{tag}.png")
                plot_reconstructions(model, self.X[test_idx], fig_dir / f"reconstruccion_{tag}.png",
                                     f"{name.upper()} d={d}: imágenes de TEST")
                codes_path = self.out / "codes" / f"{tag}_s{SEED}.pt"
                if codes_path.exists():
                    codes = load_checkpoint(codes_path)["codes"]
                    split = "test" if "test" in codes else "val"
                    plot_latent_2d(codes[split]["z"], codes[split]["y"],
                                   fig_dir / f"latente2d_{tag}.png",
                                   f"{name.upper()} d={d}: z de {split.upper()} (PCA, exploratorio)")
                for clf in self.classifiers:
                    final = self.out / "final" / f"{tag}_{clf}_s{SEED}.pt"
                    if final.exists():
                        cm = load_checkpoint(final)["confusion"]
                        plot_confusion(cm, fig_dir / f"confusion_{tag}_{clf}.png",
                                       f"{name.upper()} d={d} + {clf.upper()}: TEST (semilla {SEED})")
        summary_path = self.out / "final_summary.csv"
        if summary_path.exists():
            summary = pd.read_csv(summary_path)
            plot_f1_bars(summary, fig_dir / "macro_f1_test.png",
                         f"{DATASET_TITLES.get(self.dataset, self.dataset)}: macro-F1 TEST (media ± desv., 3 semillas)")
            table = results_table(summary)
            table.to_csv(self.out / "tabla_resultados.csv", index=False)
            (self.out / "tabla_resultados.md").write_text(to_markdown(table), encoding="utf-8")
            self.log(to_markdown(table))
        self.log(f"Figuras en {fig_dir}")