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

# 2. Definición del Modelo Voce-Swift
def voce_swift_model(epsilon, alpha, K, n, b):
    """
    Modelo combinado Voce-Swift.
    alpha: Factor de ponderación entre Swift y Voce (0 <= alpha <= 1).
    """
    # Modelo de Swift
    swift_term = K * (epsilon_0 + epsilon) ** n
    # Modelo de Voce
    sigma_0 = sigma_real_total[0]  # Esfuerzo de fluencia (primer dato experimental)
    esfuerzo_maximo = np.max(sigma_real_total)  # Esfuerzo máximo
    Q_fijo = esfuerzo_maximo - sigma_0  # Endurecimiento saturado fijo
    voce_term = sigma_0 + Q_fijo * (1 - np.exp(-b * epsilon))
    # Combinación lineal ponderada
    return alpha * swift_term + (1 - alpha) * voce_term

# 3. Parámetros iniciales y cálculo de epsilon_0
modulo_young = 200000  # Módulo de Young en MPa (ajustar según el material)
esfuerzo_fluencia = sigma_real_total[0]  # Esfuerzo de fluencia (primer dato experimental)
epsilon_0 = esfuerzo_fluencia / modulo_young  # Deformación inicial fija
print(f"Esfuerzo de fluencia (σ₀): {esfuerzo_fluencia:.2f} MPa")
print(f"Epsilon_0 calculado: {epsilon_0:.6f}")

# 4. Filtrar outliers (opcional, pero recomendado)
def filtrar_outliers_iterativo(epsilon, sigma_real, umbral=2.5, max_iter=5):
    epsilon_filtrado, sigma_filtrado = epsilon, sigma_real
    for _ in range(max_iter):
        initial_guess = [0.5, np.max(sigma_filtrado), 0.2, 470.0]  # Estimación inicial
        bounds = ([0, 1e-8, 1e-8, 0], [1, 10000, 2.0, 5000])  # Límites ampliados
        try:
            params, _ = curve_fit(voce_swift_model, epsilon_filtrado, sigma_filtrado, p0=initial_guess, bounds=bounds, maxfev=5000)
            sigma_predicho = voce_swift_model(epsilon_filtrado, *params)
            residuos = np.abs(sigma_filtrado - sigma_predicho)
            umbral_residuos = umbral * np.std(residuos)
            mask = residuos < umbral_residuos
            if np.all(mask):
                break
            epsilon_filtrado, sigma_filtrado = epsilon_filtrado[mask], sigma_filtrado[mask]
        except RuntimeError:
            break
    return epsilon_filtrado, sigma_filtrado

epsilon_total, sigma_real_total = filtrar_outliers_iterativo(epsilon_total, sigma_real_total)

# 5. Optimización robusta con curve_fit usando todos los datos
try:
    initial_guess = [0.5, np.max(sigma_real_total), 0.2, 470.0]  # Estimación inicial
    bounds = (
        [0, 1e-8, 1e-8, 0],  # Límites inferiores ampliados
        [1, 10000, 2.0, 5000]  # Límites superiores ampliados
    )
    # Asignar pesos equilibrados
    weights = np.ones_like(sigma_real_total)
    
    params_opt, _ = curve_fit(voce_swift_model, epsilon_total, sigma_real_total, p0=initial_guess, bounds=bounds, sigma=weights, maxfev=1000000)
    alpha_opt, K_opt, n_opt, b_opt = params_opt
except RuntimeError:
    print("⚠️ Error: No se pudo realizar el ajuste. Verifica los datos experimentales.")
    exit()

print(f"\nParámetros optimizados:")
print(f"α (optimizado): {alpha_opt:.4f}")
print(f"K (optimizado): {K_opt:.2f}")
print(f"n (optimizado): {n_opt:.4f}")
print(f"b (optimizado): {b_opt:.4f}")

# 6. Calcular R² (coeficiente de determinación)
sigma_predicho = voce_swift_model(epsilon_total, alpha_opt, K_opt, n_opt, b_opt)
ss_res = np.sum((sigma_real_total - sigma_predicho) ** 2)  # Suma de cuadrados de los residuos
ss_tot = np.sum((sigma_real_total - np.mean(sigma_real_total)) ** 2)  # Suma total de cuadrados
r2 = 1 - (ss_res / ss_tot)  # Coeficiente de determinación

# Interpretación de R²
if r2 == 1:
    interpretacion_r2 = "Ajuste perfecto."
elif r2 > 0.999:
    interpretacion_r2 = "Excelente ajuste (R² > 0.999)."
elif r2 > 0.7:
    interpretacion_r2 = "Buen ajuste."
elif r2 > 0.5:
    interpretacion_r2 = "Ajuste moderado."
else:
    interpretacion_r2 = "Ajuste pobre."

print(f"\nCoeficiente de Determinación (R²): {r2:.6f}")
print(f"Interpretación de R²: {interpretacion_r2}")

# 7. Gráfica comparativa
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 7))

# Datos experimentales
ax.scatter(epsilon_total, sigma_real_total, color='red', label='Datos experimentales', s=50, alpha=0.8, zorder=5)

# Curva ajustada con el modelo Voce-Swift
ax.plot(epsilon_total, sigma_predicho, color='blue', linewidth=2.5,
        label=f'Modelo Voce-Swift\n'
              f'α = {alpha_opt:.4f}\n'
              f'K = {K_opt:.2f}\n'
              f'n = {n_opt:.4f}\n'
              f'b = {b_opt:.4f}')

ax.set_title('Ajuste del Modelo Voce-Swift', fontsize=16)
ax.set_xlabel('Deformación ($\\epsilon$)', fontsize=12)
ax.set_ylabel('Esfuerzo ($\\sigma$)', fontsize=12)
ax.legend(fontsize=11)
ax.tick_params(axis='both', which='major', labelsize=10)
plt.tight_layout()
plt.show()

# 8. Guardar resultados en CSV
df_resultados = pd.DataFrame({
    "deformacion": epsilon_total,
    "esfuerzo_real": sigma_real_total,
    "esfuerzo_predicho_voce_swift": sigma_predicho,
    "alpha_optimizado": [alpha_opt] * len(epsilon_total),
    "K_optimizado": [K_opt] * len(epsilon_total),
    "n_optimizado": [n_opt] * len(epsilon_total),
    "b_optimizado": [b_opt] * len(epsilon_total),
    "r_cuadrado": [r2] * len(epsilon_total),
})

os.makedirs("output", exist_ok=True)
ruta_salida = "output/resultados_voce_swift.csv"
df_resultados.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
print(f"✅ Resultados del ajuste guardados exitosamente en: {ruta_salida}")