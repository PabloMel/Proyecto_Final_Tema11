# Predicción Automática del Valor de Propiedades Inmobiliarias (Tema 11)

Proyecto Semestral de Inteligencia Artificial (2026-2) — Universidad del Bío-Bío.  
**Integrantes:** Pablo Melgarejo Pezoa, Pedro Marín Gallegos y Renato Espinoza López.  
**Profesora:** Danelys Brito.

---

## Descripción (Entrega Final)

Sistema completo de aprendizaje automático supervisado (regresión) para estimar el precio de venta (`SalePrice`, en USD) de propiedades residenciales a partir de su ubicación, superficie y características constructivas, acompañado de su margen de error esperado (`± MAE`).

### Evolución técnica implementada en el proyecto
1. **Avance 1 (Baselines sin fuga de datos):** `DummyRegressor(strategy="median")` (`MAE = $59,568`), Regresión Lineal Simple sobre `GrLivArea` (`MAE = $38,341`) y Regresión Lineal Múltiple sobre 36 variables numéricas (`MAE = $22,979`, `R² = 0.8231`).
2. **Avance 2 (Ingeniería de variables + 43 categóricas):** creación dentro de `Pipeline` (`FunctionTransformer`) de `TotalSF`, `HouseAge`, `RemodAge` y `TotalBath`, codificación heterogénea con `ColumnTransformer` (`305` columnas post One-Hot), partición `60/20/20` + `CV 5-fold` y comparación de **Ridge**, **Lasso**, **Random Forest** y **Gradient Boosting** (`MAE = $15,373`, `R² = 0.9116`).
3. **Entrega Final (Mitigación de asimetría `log1p` y Ensamble Híbrido):**
   - `Lasso + log1p(SalePrice)` (`TransformedTargetRegressor` con `alpha=0.0005`): alcanza el menor error cuadrático global (**`RMSE = $22,554`**, **`R² = 0.9337`**).
   - `Ensamble Híbrido Final` (`VotingRegressor` combinando 50% `Lasso log1p` + 50% `Gradient Boosting Optimizado`): alcanza el menor error absoluto global (**`MAE = $14,387`** en prueba, `-37.4%` vs. Avance 1, `R² = 0.9295`).

### Fuente y citación de datos
* **Dataset:** *House Prices - Advanced Regression Techniques* (Ames Housing Dataset, De Cock 2011; distribuido públicamente en Kaggle para fines académicos).
* **Enlace:** https://www.kaggle.com/c/house-prices-advanced-regression-techniques

---

## Estructura del proyecto

```text
Proyecto_Final_Tema11/
├── src/
│   ├── __init__.py
│   └── modeling.py          # Ingeniería, pipelines, 12 modelos, CV y predicción por lote
├── app.py                   # Interfaz Streamlit final (4 pestañas operativas + descarga CSV)
├── main.py                  # Reporte reproducible por consola
├── train.csv                # Conjunto de entrenamiento (1,460 viviendas, Kaggle)
├── test.csv                 # Conjunto sin etiqueta para pruebas de tasación masiva
├── data_description.txt     # Diccionario oficial de las 79 variables
├── requirements.txt         # Dependencias del entorno
└── README.md                # Guía completa de ejecución
```

---

## Instalación y ejecución desde cero

1. **Ubicarse en la carpeta del proyecto:**
   ```bash
   cd Proyecto_Final_Tema11
   ```

2. **Crear y activar un entorno virtual** (Python 3.11+ recomendado):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   En Linux/macOS:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar el entrenamiento y evaluación completa en consola:**
   ```bash
   python main.py
   ```

5. **Lanzar la aplicación web en Streamlit:**
   ```bash
   streamlit run app.py
   ```

---

## Consideración ética
Los modelos fueron entrenados con registros históricos de Ames, Iowa (2006–2010). La aplicación reporta siempre el error esperado (`± MAE`) como herramienta académica de apoyo orientativo y no reemplaza una tasación inmobiliaria profesional.
