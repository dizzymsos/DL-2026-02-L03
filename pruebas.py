from src.config import SEED
from src.data import get_splits, load_dataset, make_loader
from src.features import prepare_codes
from src.models import build_autoencoder
from src.training import fit_classifier, train_autoencoder
from src.utils import get_device, set_seed

device = get_device()
X, y = load_dataset("olivetti")
s = get_splits(y, "results/splits/olivetti_splits.npz")
n_classes = int(y.max()) + 1

set_seed(SEED)
train_loader = make_loader(X, y, s["train"], shuffle=True, seed=SEED)
val_loader = make_loader(X, y, s["val"])
cae = build_autoencoder("cae", 32)
train_autoencoder(cae, "cae", train_loader, val_loader, device, epochs=100, verbose=False)

loaders = {k: make_loader(X, y, s[k]) for k in ("train", "val")}
codes, mean, std = prepare_codes(cae, loaders, device)
print("z TRAIN:", tuple(codes["train"]["z"].shape), "z VAL:", tuple(codes["val"]["z"].shape))

from src.training import run_search

for clf in ("cnn1d", "fcn"):
    r = run_search("olivetti", "cae", 32, clf, codes, n_classes, device, verbose=False)
    print(f"{clf}: mejor macro-F1 VAL {r['best_value']:.3f} (época {r['best_epoch']}), "
          f"{r['n_complete']} completos, {r['n_pruned']} podados")
    print("   parámetros:", r["best_params"])