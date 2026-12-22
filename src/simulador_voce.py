import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit

# 1. Cargar datos
ruta_csv = "data/datos_sinteticos_ejemplo.csv"

try:
    datos_experimentales = pd.read_csv(ruta_csv)
    epsilon_total = datos_experimentales['deformacion'].to_numpy()
    sigma_real_total = datos_experimentales['esfuerzo'].to_numpy()
except FileNotFoundError:
    print(f"Error: No se pudo encontrar el archivo en la ruta especificada: {ruta_csv}")
    exit()
except KeyError as e:
    print(f"Error: El archivo CSV debe contener la columna: {e.args[0]}")
    exit()

# 2. Definición del Modelo de Voce con Q fijo
def voce_model(epsilon, b):
    return sigma_0 + Q_fijo * (1 - np.exp(-b * epsilon))

# 3. Identificar parámetros experimentales clave
sigma_0 = sigma_real_total[0]  # Esfuerzo de fluencia (primer dato experimental, sin optimizar)
esfuerzo_maximo = np.max(sigma_real_total)  # Esfuerzo máximo
Q_fijo = esfuerzo_maximo - sigma_0  # Endurecimiento saturado fijo

print(f"Esfuerzo de fluencia (σ₀): {sigma_0:.2f} MPa")
print(f"Esfuerzo máximo (σ_max): {esfuerzo_maximo:.2f} MPa")
print(f"Endurecimiento saturado fijo (Q): {Q_fijo:.2f} MPa")

# Estimación inicial de b
if Q_fijo > 0 and esfuerzo_maximo > sigma_0:
    b_estimado = Q_fijo / (esfuerzo_maximo - sigma_0)  # Mejora en la estimación inicial
else:
    b_estimado = 470.3193764  # Valor inicial predeterminado basado en resultados previos

print(f"Estimación inicial de b: {b_estimado:.4f}")

# 4. Optimización robusta con curve_fit usando todos los datos
try:
    initial_guess = [b_estimado]  # Solo optimizamos b
    bounds = (
        [0],  # Límite inferior: b ≥ 0
        [1000]  # Ampliamos el límite superior para mayor flexibilidad
    )
    
    # Asignar pesos específicos para dar más importancia a la región plástica y al esfuerzo máximo
    weights = np.ones_like(sigma_real_total)  # Pesos iniciales
    weights[sigma_real_total > sigma_0] *= 10  # Mayor peso en la zona plástica
    weights[np.isclose(sigma_real_total, esfuerzo_maximo, atol=1e-1)] *= 10  # Mayor peso cerca del esfuerzo máximo
    
    # Usamos Q_fijo y sigma_0 fijos en el modelo
    params_opt, _ = curve_fit(voce_model, epsilon_total, sigma_real_total, p0=initial_guess, bounds=bounds, sigma=weights, maxfev=200000)
    b_opt = params_opt[0]
except RuntimeError:
    print("⚠️ Error: No se pudo realizar el ajuste. Verifica los datos experimentales.")
    exit()

print(f"\nParámetros optimizados:")
print(f"b (optimizado): {b_opt:.4f}")

# 5. Calcular R² (coeficiente de determinación)
sigma_predicho = voce_model(epsilon_total, b_opt)
ss_res = np.sum((sigma_real_total - sigma_predicho) ** 2)  # Suma de cuadrados de los residuos
ss_tot = np.sum((sigma_real_total - np.mean(sigma_real_total)) ** 2)  # Suma total de cuadrados
r2 = 1 - (ss_res / ss_tot)  # Coeficiente de determinación

# Interpretación de R²
if r2 == 1:
    interpretacion_r2 = "Ajuste perfecto."
elif r2 > 0.7:
    interpretacion_r2 = "Buen ajuste."
elif r2 > 0.5:
    interpretacion_r2 = "Ajuste moderado."
else:
    interpretacion_r2 = "Ajuste pobre."

print(f"\nCoeficiente de Determinación (R²): {r2:.4f}")
print(f"Interpretación de R²: {interpretacion_r2}")

# 6. Gráfica comparativa
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 7))

# Datos experimentales
ax.scatter(epsilon_total, sigma_real_total, color='red', label='Datos experimentales', s=50, alpha=0.8, zorder=5)

# Curva ajustada con el modelo de Voce
ax.plot(epsilon_total, sigma_predicho, color='blue', linewidth=2.5,
        label=f'Modelo Voce\n$\sigma_0 = {sigma_0:.2f}$\n$Q = {Q_fijo:.2f}$\n$b = {b_opt:.4f}$')

# Resaltar la zona plástica
ax.axhline(y=sigma_0, color='green', linestyle='--', linewidth=1.5, label=f'Esfuerzo de fluencia ($\sigma_0$) = {sigma_0:.2f}')

ax.set_title('Ajuste del Modelo de Voce', fontsize=16)
ax.set_xlabel('Deformación ($\\epsilon$)', fontsize=12)
ax.set_ylabel('Esfuerzo ($\\sigma$)', fontsize=12)
ax.legend(fontsize=11)
ax.tick_params(axis='both', which='major', labelsize=10)
plt.tight_layout()
plt.show()

# 7. Guardar resultados en CSV
df_resultados = pd.DataFrame({
    "deformacion": epsilon_total,
    "esfuerzo_real": sigma_real_total,
    "esfuerzo_predicho_voce": sigma_predicho,
    "sigma_0_fijo": [sigma_0] * len(epsilon_total),
    "Q_fijo": [Q_fijo] * len(epsilon_total),
    "b_optimizado": [b_opt] * len(epsilon_total),
    "r_cuadrado": [r2] * len(epsilon_total),
})

os.makedirs("output", exist_ok=True)
ruta_salida = "output/resultados_voce.csv"
df_resultados.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
print(f"✅ Resultados del ajuste guardados exitosamente en: {ruta_salida}")