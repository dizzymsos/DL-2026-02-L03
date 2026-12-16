"""Punto de entrada del Lab 03

Ejemplos:
    python main.py --dataset olivetti --stage search
    python main.py --dataset olivetti --stage final
    python main.py --dataset olivetti --stage report
    python main.py --dataset lfw --stage all
    python main.py --dataset olivetti --stage search --encoders cae --dims 32   # prueba rápida
"""
import argparse

from src.config import CLASSIFIERS, DATASETS, ENCODERS, EPOCHS_AE, LATENT_DIMS, N_TRIALS
from src.experiment import ExperimentRunner
from src.utils import get_device


def parse_args():
    p = argparse.ArgumentParser(description="Codificación y reconocimiento de rostros")
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--stage", required=True, choices=["search", "final", "report", "all"],
                   help="search: Pasos 1-7 (solo VAL). final: Paso 8 (3 semillas y TEST). "
                        "report: figuras y tablas.")
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=ENCODERS)
    p.add_argument("--dims", nargs="+", type=int, default=list(LATENT_DIMS))
    p.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS), choices=CLASSIFIERS)
    p.add_argument("--epochs-ae", type=int, default=EPOCHS_AE,
                   help="Tope de épocas de los autoencoders (solo cambiar para pruebas)")
    p.add_argument("--trials", type=int, default=N_TRIALS,
                   help="Trials de Optuna por estudio (solo cambiar para pruebas)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    runner = ExperimentRunner(args.dataset, get_device(), encoders=args.encoders,
                              latent_dims=args.dims, classifiers=args.classifiers,
                              epochs_ae=args.epochs_ae, n_trials=args.trials,
                              verbose=not args.quiet)
    if args.stage in ("search", "all"):
        runner.run_search()
    if args.stage in ("final", "all"):
        runner.run_final()
    if args.stage in ("report", "all"):
        runner.run_report()


if __name__ == "__main__":
    main()