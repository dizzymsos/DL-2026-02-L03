"""Un paso de entrenamiento por lote para cada autoencoder.

Cada función recibe el modelo, el lote de imágenes, los optimizadores y la
configuración, actualiza los pesos y devuelve un diccionario con las métricas
del lote (para registrar las curvas por época).
"""
import torch
from torch import nn

N_PIXELS = 64 * 64


def cae_step(model, x, optimizers, cfg):
    """CAE: MSE entre x_hat y x"""
    opt = optimizers["rec"]
    opt.zero_grad()
    x_hat = model(x)
    loss = nn.functional.mse_loss(x_hat, x)
    loss.backward()
    opt.step()
    return {"loss": loss.item(), "mse": loss.item()}


def cvae_loss(x_hat, x, mu, logvar, beta):
    """Pérdida del CVAE: suma por píxel y por dimensión, luego media del lote"""
    rec = (x_hat - x).square().flatten(1).sum(1)                              # [B]
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)          # [B]
    loss = (rec + beta * kl).mean()
    return loss, rec.mean(), kl.mean()


def cvae_step(model, x, optimizers, cfg):
    """CVAE: reconstrucción + beta * KL. Se reporta también el MSE por píxel."""
    opt = optimizers["rec"]
    opt.zero_grad()
    x_hat, mu, logvar = model(x)
    loss, rec, kl = cvae_loss(x_hat, x, mu, logvar, cfg["beta"])
    loss.backward()
    opt.step()
    return {"loss": loss.item(), "mse": rec.item() / N_PIXELS, "kl": kl.item()}


def caae_step(model, x, optimizers, cfg):
    """CAAE: tres fases por lote, en este orden"""
    bce = nn.functional.binary_cross_entropy_with_logits
    D = model.discriminator

    # 1) Reconstrucción: actualiza E y G
    optimizers["rec"].zero_grad()
    x_hat = model(x)
    rec = nn.functional.mse_loss(x_hat, x)
    rec.backward()
    optimizers["rec"].step()

    # 2) Discriminador: prior = 1, códigos E(x) = 0. Detach: no toca a E
    D.requires_grad_(True)
    optimizers["D"].zero_grad()
    prior = model.sample_prior(x.size(0), device=x.device)
    real = D(prior)
    fake = D(model.encode(x).detach())
    loss_D = bce(real, torch.ones_like(real)) + bce(fake, torch.zeros_like(fake))
    loss_D.backward()
    optimizers["D"].step()

    # 3) Adversarial: E intenta que D clasifique sus códigos como prior.
    #    D congelado: el gradiente pasa por D hacia E, pero D no cambia.
    D.requires_grad_(False)
    optimizers["E"].zero_grad()
    fake = D(model.encode(x))
    loss_adv = bce(fake, torch.ones_like(fake))
    (cfg["lambda_adv"] * loss_adv).backward()
    optimizers["E"].step()
    D.requires_grad_(True)

    return {"loss": rec.item(), "mse": rec.item(),
            "loss_D": loss_D.item(), "loss_adv": loss_adv.item()}


TRAIN_STEPS = {"cae": cae_step, "cvae": cvae_step, "caae": caae_step}


def make_optimizers(model, name, lr, lr_adv=None):
    """Adam para cada grupo de parámetros que se actualiza por separado.

    En el CAAE, opt_D y opt_E usan lr_adv: con Adam el tamaño del paso casi
    no depende de lambda_adv, así que lr_adv controla la fuerza adversarial.
    """
    if name == "caae":
        lr_adv = lr if lr_adv is None else lr_adv
        return {
            "rec": torch.optim.Adam(model.autoencoder_parameters(), lr=lr),      # E + G
            "D": torch.optim.Adam(model.discriminator.parameters(), lr=lr_adv),  # D
            "E": torch.optim.Adam(model.encoder_parameters(), lr=lr_adv),        # solo E
        }
    return {"rec": torch.optim.Adam(model.parameters(), lr=lr)}


@torch.no_grad()
def evaluate_reconstruction(model, name, loader, device, cfg):
    """Métricas de VAL (o TEST) sin gradientes y en modo eval.

    - mse: MSE promedio por píxel reconstruyendo desde encode(x)
      (en el CVAE, desde mu). Es la métrica comparable entre los tres
      encoders y la que usa la parada temprana (PPT, Paso 2).
    - CVAE: además la pérdida total y la KL, con z muestreado como en TRAIN.
    """
    model.eval()
    totals, n = {}, 0
    for x, _ in loader:
        x = x.to(device)
        x_hat = model.decode(model.encode(x))
        batch = {"mse": nn.functional.mse_loss(x_hat, x).item()}
        if name == "cvae":
            x_s, mu, logvar = model(x)
            loss, _, kl = cvae_loss(x_s, x, mu, logvar, cfg["beta"])
            batch.update(loss=loss.item(), kl=kl.item())
        for k, v in batch.items():
            totals[k] = totals.get(k, 0.0) + v * x.size(0)
        n += x.size(0)
    return {k: v / n for k, v in totals.items()}