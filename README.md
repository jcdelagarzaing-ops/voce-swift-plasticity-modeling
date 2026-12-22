# Modelado Numérico de Plasticidad — Modelos Voce, Swift y Voce–Swift

Scripts en **Python** (`scipy.optimize.curve_fit`, `numpy`, `pandas`, `matplotlib`) y **Scilab** para automatizar la identificación y optimización numérica de parámetros constitutivos de endurecimiento plástico en curvas **esfuerzo–deformación** ($\sigma - \varepsilon$), incluyendo filtrado iterativo de valores atípicos (*outliers*), cálculo de $R^2$ y exportación de resultados a CSV.

> **Nota sobre los datos:** Este repositorio incluye exclusivamente un **dataset sintético de demostración** (`data/datos_sinteticos_ejemplo.csv`) generado matemáticamente por `src/generar_datos_sinteticos.py`. No contiene datos experimentales reales de terceros.

---

## Modelos Constitutivos Implementados

- **Voce (saturación exponencial):** $\sigma(\varepsilon) = \sigma_0 + Q\left(1 - e^{-b\varepsilon}\right)$
- **Swift (ley de potencia):** $\sigma(\varepsilon) = K(\varepsilon_0 + \varepsilon)^n$
- **Voce–Swift combinado:** $\sigma(\varepsilon) = \alpha \cdot \sigma_{\text{Swift}}(\varepsilon) + (1 - \alpha) \cdot \sigma_{\text{Voce}}(\varepsilon)$, con $0 \le \alpha \le 1$

---

## Estructura del Repositorio

```text
voce-swift-plasticity-modeling/
├── src/
│   ├── generar_datos_sinteticos.py   # Generador reproducible de datos sintéticos de ejemplo
│   ├── simulador_voce.py             # Ajuste e identificación del modelo de Voce
│   ├── simulador_swift.py            # Ajuste e identificación del modelo de Swift
│   └── simulador_voce_swift.py       # Ajuste combinado Voce-Swift + filtro iterativo de outliers
├── scilab/
│   └── optimizacion_voce_swift.sci   # Implementación equivalente en Scilab
├── data/
│   └── datos_sinteticos_ejemplo.csv  # Curva teórica sintética con ruido gaussiano leve
└── requirements.txt
```

---

## Cómo Ejecutar

```bash
pip install -r requirements.txt
python src/generar_datos_sinteticos.py   # opcional: regenerar dataset de ejemplo
python src/simulador_voce_swift.py       # ajusta el modelo y guarda resultados en output/
```

También puedes ejecutar `python src/simulador_voce.py` o `python src/simulador_swift.py`. Para usar tu propio archivo CSV, reemplaza `data/datos_sinteticos_ejemplo.csv` manteniendo las columnas `deformacion` y `esfuerzo`.

---

## Autor
**José Carlos De La Garza Paz** · Ingeniería Mecatrónica (TecNM / ITM) · `jcdelagarza.ing@gmail.com`
