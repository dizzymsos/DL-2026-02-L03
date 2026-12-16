from src.config import SEED
from src.data import get_splits, load_dataset, make_loader
from src.models import build_autoencoder
from src.training import train_autoencoder
from src.utils import get_device, set_seed

device = get_device()
X, y = load_dataset("olivetti")
s = get_splits(y, "results/splits/olivetti_splits.npz")
train_loader = make_loader(X, y, s["train"], shuffle=True)
val_loader = make_loader(X, y, s["val"])

for lr_adv in (1e-4, 3e-5, 1e-5):
    for seed in (42, 123, 2026):
        set_seed(seed)
        train_loader = make_loader(X, y, s["train"], shuffle=True, seed=seed)
        model = build_autoencoder("caae", 32)
        r = train_autoencoder(model, "caae", train_loader, val_loader, device,
                              epochs=100, lambda_adv=1.0, lr_adv=lr_adv, verbose=False)
        last = r["history"][r["best_epoch"] - 1]
        print(f"lr_adv={lr_adv} seed={seed}: mejor época {r['best_epoch']}, "
              f"val_mse {r['best_val_mse']:.5f}, loss_D {last['train_loss_D']:.3f}, "
              f"loss_adv {last['train_loss_adv']:.3f}")