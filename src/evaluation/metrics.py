"""Métricas de clasificación sin sklearn (notebook, bloque 15.1) y predicción."""
import torch


def confusion_counts(real, predicted, n_classes):
    """Matriz de confusión [C, C]: filas = clase real, columnas = clase predicha."""
    real = torch.as_tensor(real, dtype=torch.long).cpu()
    predicted = torch.as_tensor(predicted, dtype=torch.long).cpu()
    return torch.bincount(n_classes * real + predicted,
                          minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def macro_f1(real, predicted, n_classes):
    """Promedio simple del F1 de cada identidad: F1_c = 2 TP / (2 TP + FP + FN).

    Una identidad sin aciertos (o sin muestras ni predicciones) aporta F1 = 0.
    """
    cm = confusion_counts(real, predicted, n_classes).float()
    denominator = cm.sum(0) + cm.sum(1)          # (TP + FP) + (TP + FN)
    return (2 * cm.diag() / denominator.clamp_min(1)).mean().item()


def accuracy(real, predicted):
    real = torch.as_tensor(real).cpu()
    predicted = torch.as_tensor(predicted).cpu()
    return (real == predicted).float().mean().item()


@torch.no_grad()
def predict(model, z, device, batch_size=512):
    """Identidad predicha para cada código z [N, d], en modo eval."""
    model.eval()
    preds = [model(z[i:i + batch_size].to(device)).argmax(1).cpu()
             for i in range(0, len(z), batch_size)]
    return torch.cat(preds)


def classification_report(model, z, y, n_classes, device):
    """Macro-F1, accuracy y matriz de confusión de un clasificador."""
    pred = predict(model, z, device)
    return {"macro_f1": macro_f1(y, pred, n_classes),
            "accuracy": accuracy(y, pred),
            "confusion": confusion_counts(y, pred, n_classes)}