"""Tablas para el informe: media ± desviación de las tres semillas"""


def pm(mean, std, decimals=3):
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def results_table(summary):
    """Tabla legible: calidad (macro-F1, accuracy, MSE) y costo (tiempo, parámetros)."""
    rows = []
    for _, r in summary.sort_values(["encoder", "latent_dim", "classifier"]).iterrows():
        rows.append({
            "Encoder": r["encoder"].upper(), "d": int(r["latent_dim"]),
            "Clasificador": "CNN 1D" if r["classifier"] == "cnn1d" else "FCN-1D",
            "Macro-F1 TEST": pm(r["test_macro_f1_mean"], r["test_macro_f1_std"]),
            "Accuracy TEST": pm(r["test_accuracy_mean"], r["test_accuracy_std"]),
            "MSE TEST": pm(r["test_mse_mean"], r["test_mse_std"], 5),
            "Tiempo encoder (s)": pm(r["enc_time_s_mean"], r["enc_time_s_std"], 1),
            "Tiempo clasificador (s)": pm(r["clf_time_s_mean"], r["clf_time_s_std"], 1),
            "Parámetros encoder": int(r["enc_params"]),
            "Parámetros clasificador": int(r["clf_params"]),
        })
    import pandas as pd
    return pd.DataFrame(rows)


def to_markdown(df):
    """Tabla en markdown sin dependencias extra"""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)