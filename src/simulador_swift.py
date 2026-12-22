import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import curve_fit
from lmfit import Model, Parameters
from scipy.stats import shapiro

# 1. Cargar datos
ruta_csv = "data/datos_sinteticos_ejemplo.csv"

try:
    datos_experimentales = pd.read_csv(ruta_csv)
    epsilon = datos_experimentales['deformacion'].to_numpy()
    sigma_real = datos_experimentales['esfuerzo'].to_numpy()
except FileNotFoundError:
    print(f"Error: No se pudo encontrar el archivo en la ruta especificada: {ruta_csv}")
    exit()
except KeyError as e:
    print(f"Error: El archivo CSV debe contener la columna: {e.args[0]}")
    exit()

# 2. Definición del Modelo de Swift
def swift_model(epsilon, K, n, epsilon_0):
    """Modelo de endurecimiento por deformación de Swift."""
    return K * (epsilon_0 + epsilon) ** n

# 3. Filtrar outliers (opcional, pero recomendado)
def filtrar_outliers_iterativo(epsilon, sigma_real, umbral=2.5, max_iter=5):
    epsilon_filtrado, sigma_filtrado = epsilon, sigma_real
    for _ in range(max_iter):
        initial_guess = [np.max(sigma_filtrado), 0.2, 0.01]
        bounds = ([1e-6, 1e-6, 1e-6], [5000, 1.0, 0.5])
        try:
            params, _ = curve_fit(swift_model, epsilon_filtrado, sigma_filtrado, p0=initial_guess, bounds=bounds, maxfev=5000)
            sigma_predicho = swift_model(epsilon_filtrado, *params)
            residuos = np.abs(sigma_filtrado - sigma_predicho)
            umbral_residuos = umbral * np.std(residuos)
            mask = residuos < umbral_residuos
            # Si no se eliminan más puntos, detenemos el bucle.
            if np.all(mask):
                break
            epsilon_filtrado, sigma_filtrado = epsilon_filtrado[mask], sigma_filtrado[mask]
        except RuntimeError:
            # Si curve_fit no converge, detenemos el filtrado.
            break
    return epsilon_filtrado, sigma_filtrado

epsilon, sigma_real = filtrar_outliers_iterativo(epsilon, sigma_real)

# 4. Calcular epsilon_0 a partir del primer dato experimental
# Suponemos que el primer punto representa el esfuerzo de fluencia
esfuerzo_fluencia = sigma_real[0]  # Primer valor de esfuerzo (inicio de los datos experimentales)
modulo_young = 200000 # Módulo de Young en MPa (ajustar según el material)

# Calculamos epsilon_0 usando la fórmula epsilon_0 = sigma_y / E
epsilon_0_calculado = esfuerzo_fluencia / modulo_young

print(f"Esfuerzo de fluencia (σ_y): {esfuerzo_fluencia:.2f} MPa")
print(f"Epsilon_0 calculado: {epsilon_0_calculado:.6f}")

# 5. Usar lmfit para el ajuste final con epsilon_0 fijo
model = Model(swift_model)
params = Parameters()

# Parámetros a optimizar (K y n)
params.add('K', value=np.max(sigma_real), min=1.0, max=5000)
params.add('n', value=0.2, min=1e-6, max=1.0)
params.add('epsilon_0', value=epsilon_0_calculado, vary=False)  # Fijamos epsilon_0

# Pesos (opcional): útil si los errores no son uniformes.
weights = 1 / (sigma_real + 1e-5)  # Evita división por cero

# Realizar el ajuste
result = model.fit(sigma_real, params, epsilon=epsilon, weights=weights)

# Obtener resultados optimizados
K_opt = result.params['K'].value
n_opt = result.params['n'].value
epsilon_0_opt = result.params['epsilon_0'].value  # Este será tu valor fijo

# Imprimir reporte detallado del ajuste
print("✅ Reporte del ajuste con lmfit:")
print(result.fit_report())

# 6. Cálculo de R²
sigma_predicho = swift_model(epsilon, K_opt, n_opt, epsilon_0_opt)
ss_res = np.sum((sigma_real - sigma_predicho) ** 2)
ss_tot = np.sum((sigma_real - np.mean(sigma_real)) ** 2)
r2 = 1 - (ss_res / ss_tot)
print(f"\nCoeficiente de Determinación R² = {r2:.5f}")

# 7. Análisis de residuos
residuos = sigma_real - sigma_predicho
shapiro_test = shapiro(residuos)
print(f"Prueba de Shapiro-Wilk para normalidad de residuos: p-value = {shapiro_test.pvalue:.5f}")

# 8. Gráfica comparativa
plt.style.use('seaborn-v0_8-whitegrid')
fig, ax = plt.subplots(figsize=(10, 7))

ax.scatter(epsilon, sigma_real, color='red', label='Datos experimentales (filtrados)', s=50, alpha=0.8, zorder=5)
ax.plot(epsilon, sigma_predicho, color='blue', linewidth=2.5,
        label=f'Modelo Swift ajustado\n$K = {K_opt:.2f}$\n$n = {n_opt:.4f}$\n$\\epsilon_0 = {epsilon_0_opt:.5f}$ (fijo)')

ax.set_title('Ajuste del Modelo de Swift con $\\epsilon_0$ Fijo', fontsize=16)
ax.set_xlabel('Deformación ($\\epsilon$)', fontsize=12)
ax.set_ylabel('Esfuerzo ($\\sigma$)', fontsize=12)
ax.legend(fontsize=11)
ax.tick_params(axis='both', which='major', labelsize=10)
plt.tight_layout()
plt.show()

# Gráfica de residuos
fig, ax = plt.subplots(figsize=(10, 5))
ax.scatter(epsilon, residuos, color='green', alpha=0.7, s=40)
ax.axhline(0, color='black', linestyle='--', linewidth=1.5)
ax.set_title('Análisis de Residuos', fontsize=16)
ax.set_xlabel('Deformación ($\\epsilon$)', fontsize=12)
ax.set_ylabel('Residuos ($\sigma_{real} - \sigma_{predicho}$)', fontsize=12)
plt.tight_layout()
plt.show()

# 9. Guardar resultados en un nuevo archivo CSV
df_resultados = pd.DataFrame({
    "deformacion_filtrada": epsilon,
    "esfuerzo_real_filtrado": sigma_real,
    "esfuerzo_predicho_swift": sigma_predicho,
    "desviacion": np.abs(sigma_real - sigma_predicho),  # Desviación por dato
    "K_optimizado": [K_opt] * len(epsilon),
    "n_optimizado": [n_opt] * len(epsilon),
    "epsilon_0_fijo": [epsilon_0_opt] * len(epsilon),
    "R_cuadrado": [r2] * len(epsilon)
})

# Se recomienda guardar en una nueva ruta para no sobrescribir los datos originales.
os.makedirs("output", exist_ok=True)
ruta_salida = "output/resultados_swift.csv"
df_resultados.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
print(f"✅ Resultados del ajuste guardados exitosamente en: {ruta_salida}")