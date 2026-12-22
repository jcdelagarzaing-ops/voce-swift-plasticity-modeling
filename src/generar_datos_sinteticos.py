"""Genera un dataset sintético de demostración (esfuerzo-deformación plástica)
basado únicamente en una curva constitutiva teórica con ruido gaussiano leve.
No contiene ni deriva de datos experimentales de terceros.
"""
import os
import numpy as np
import pandas as pd


def main():
    rng = np.random.default_rng(42)
    epsilon = np.linspace(0.0, 0.25, 60)

    # Parámetros teóricos ilustrativos de un acero/aleación genérica de libro de texto
    sigma_0 = 250.0
    Q_sat = 220.0
    b_true = 16.0
    K_true = 680.0
    n_true = 0.22
    eps_0 = sigma_0 / 200000.0
    alpha_true = 0.45

    voce = sigma_0 + Q_sat * (1.0 - np.exp(-b_true * epsilon))
    swift = K_true * (eps_0 + epsilon) ** n_true
    sigma_clean = alpha_true * swift + (1.0 - alpha_true) * voce

    ruido = rng.normal(0.0, 2.5, size=epsilon.shape)
    sigma_sim = np.round(sigma_clean + ruido, 3)

    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "datos_sinteticos_ejemplo.csv")
    pd.DataFrame({"deformacion": np.round(epsilon, 6), "esfuerzo": sigma_sim}).to_csv(
        out_path, index=False
    )
    print(f"Dataset sintético generado en: {out_path} ({len(epsilon)} puntos)")


if __name__ == "__main__":
    main()
