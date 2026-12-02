"""Interfaz gráfica final en Streamlit para el Proyecto Semestral (Tema 11).

Integra cuatro módulos operativos conectados en tiempo real a src/modeling.py:
1. Tasación interactiva por barrio, superficie y calidad con descarga CSV.
2. Evolución completa y comparación de los 12 modelos (Hitos 1, 2 y Final).
3. Análisis crítico: importancia de variables, efecto log1p y outliers residuales.
4. Tasación masiva por lote (carga de CSV propio o ejemplo de test.csv).
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.modeling import (
    BASE_DIR,
    CV_FOLDS,
    RANDOM_STATE,
    cargar_datos,
    entrenar_y_evaluar_modelos,
    obtener_importancia_variables,
    predecir_lote_csv,
    predecir_vivienda,
)

st.set_page_config(
    page_title="Tasación Inmobiliaria IA — Entrega Final",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource(show_spinner="Entrenando y validando los 12 modelos del proyecto...")
def obtener_artefactos():
    """Carga datos y entrena todo el catálogo una única vez por sesión."""
    df = cargar_datos()
    return entrenar_y_evaluar_modelos(df)


artefactos = obtener_artefactos()
df_resultados: pd.DataFrame = artefactos["resultados"]
resumen: dict = artefactos["resumen_datos"]
barrios_df: pd.DataFrame = artefactos["barrios_info"]
nombres_modelos: list[str] = df_resultados["Modelo"].tolist()
mejor_modelo: str = artefactos["mejor_modelo_nombre"]
indice_por_defecto = nombres_modelos.index(mejor_modelo)

etiquetas_barrio = dict(
    zip(barrios_df["Neighborhood"], barrios_df["nombre_legible"])
)
lista_codigos_barrio = barrios_df["Neighborhood"].tolist()
idx_barrio_default = (
    lista_codigos_barrio.index("CollgCr")
    if "CollgCr" in lista_codigos_barrio
    else 0
)

opciones_cocina = {
    "Ex": "Ex — Excelente",
    "Gd": "Gd — Buena",
    "TA": "TA — Típica / Estándar",
    "Fa": "Fa — Regular",
}

# ================= BARRA LATERAL: PARÁMETROS Y AVISO ÉTICO =================
st.sidebar.header("⚙️ Parámetros de la Propiedad")

modelo_seleccionado = st.sidebar.selectbox(
    "Modelo de predicción activo",
    options=nombres_modelos,
    index=indice_por_defecto,
)

st.sidebar.subheader("1. Ubicación")
neighborhood = st.sidebar.selectbox(
    "Barrio en Ames (Neighborhood)",
    options=lista_codigos_barrio,
    index=idx_barrio_default,
    format_func=lambda c: etiquetas_barrio.get(c, c),
)

st.sidebar.subheader("2. Superficie")
gr_liv_area = st.sidebar.slider(
    "Área habitable sobre suelo — GrLivArea (sq ft)",
    min_value=334,
    max_value=5642,
    value=1500,
    step=10,
)
total_bsmt_sf = st.sidebar.slider(
    "Área de sótano — TotalBsmtSF (sq ft)",
    min_value=0,
    max_value=6110,
    value=992,
    step=10,
)
total_sf_calc = gr_liv_area + total_bsmt_sf
st.sidebar.caption(
    f"Habitable: {gr_liv_area * 0.092903:.1f} m² | "
    f"Superficie total (TotalSF): **{total_sf_calc:,} sq ft** ({total_sf_calc * 0.092903:.1f} m²)"
)

st.sidebar.subheader("3. Calidad y Características")
overall_qual = st.sidebar.slider(
    "Calidad general — OverallQual (1–10)",
    min_value=1,
    max_value=10,
    value=7,
    step=1,
)
kitchen_qual = st.sidebar.selectbox(
    "Calidad de cocina — KitchenQual",
    options=list(opciones_cocina.keys()),
    index=1,
    format_func=lambda k: opciones_cocina[k],
)
year_built = st.sidebar.slider(
    "Año de construcción — YearBuilt",
    min_value=1872,
    max_value=2010,
    value=2002,
    step=1,
)
year_remod = st.sidebar.slider(
    "Año última remodelación — YearRemodAdd",
    min_value=1950,
    max_value=2010,
    value=max(2002, 1950),
    step=1,
)
col_sb1, col_sb2 = st.sidebar.columns(2)
bedroom_abv_gr = col_sb1.number_input(
    "Dormitorios", min_value=0, max_value=8, value=3, step=1
)
full_bath = col_sb2.number_input(
    "Baños compl.", min_value=0, max_value=4, value=2, step=1
)
garage_cars = st.sidebar.slider(
    "Capacidad garaje — GarageCars (autos)",
    min_value=0,
    max_value=4,
    value=2,
    step=1,
)

st.sidebar.divider()
st.sidebar.info(
    "**Aviso académico y ético:** Herramienta orientativa entrenada con datos "
    "históricos de Ames, Iowa (2006–2010). Incluye margen esperado (± MAE) y "
    "no sustituye una tasación profesional."
)

parametros_ui = {
    "Neighborhood": neighborhood,
    "GrLivArea": float(gr_liv_area),
    "TotalBsmtSF": float(total_bsmt_sf),
    "OverallQual": float(overall_qual),
    "KitchenQual": kitchen_qual,
    "YearBuilt": float(year_built),
    "YearRemodAdd": float(max(year_remod, year_built)),
    "BedroomAbvGr": float(bedroom_abv_gr),
    "FullBath": float(full_bath),
    "GarageCars": float(garage_cars),
}

# ================= PANEL PRINCIPAL =================
st.title("🏠 Predicción Automática del Valor de Propiedades Inmobiliarias")
st.caption(
    f"Entrega Final (Tema 11) — Ingeniería de variables, mitigación log1p y ensamble híbrido "
    f"(Partición 60/20/20 + CV {CV_FOLDS}-fold, random_state={RANDOM_STATE})."
)

tab_tasacion, tab_comparacion, tab_critico, tab_lote = st.tabs(
    [
        "🏷️ Tasación Interactiva",
        "📊 Evolución y Comparación (12 Modelos)",
        "🔍 Análisis Crítico, log1p y Outliers",
        "📂 Tasación Masiva (CSV)",
    ]
)

with tab_tasacion:
    calcular = st.button("Calcular Precio Estimado", type="primary")
    firma_actual = (modelo_seleccionado, tuple(sorted(parametros_ui.items())))
    if calcular or st.session_state.get("firma_calculo") != firma_actual:
        st.session_state["ultima_prediccion"] = predecir_vivienda(
            modelo=artefactos["modelos"][modelo_seleccionado],
            columnas_modelo=artefactos["columnas_por_modelo"][modelo_seleccionado],
            valores_base=artefactos["valores_base"],
            parametros_ui=parametros_ui,
        )
        st.session_state["firma_calculo"] = firma_actual

    fila_sel = df_resultados[df_resultados["Modelo"] == modelo_seleccionado].iloc[0]
    fila_base_av1 = df_resultados.iloc[2]
    precio_est = float(st.session_state["ultima_prediccion"])
    mae_sel = float(fila_sel["MAE_Test"])
    mejora_pct = (
        (float(fila_base_av1["MAE_Test"]) - mae_sel)
        / float(fila_base_av1["MAE_Test"])
        * 100.0
    )

    st.subheader(f"Resultado con: {modelo_seleccionado}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Precio Estimado (USD)",
        f"${precio_est:,.0f}",
        delta=f"Rango esperado: ${max(0.0, precio_est - mae_sel):,.0f} – ${precio_est + mae_sel:,.0f}",
        delta_color="off",
    )
    c2.metric(
        "Error Esperado — MAE (Test)",
        f"± ${mae_sel:,.0f}",
        delta=f"{mejora_pct:+.1f}% reducción vs. Lineal Múltiple Av. 1",
    )
    c3.metric("RMSE (Test)", f"${fila_sel['RMSE_Test']:,.0f}")
    c4.metric("R² (Test)", f"{fila_sel['R2_Test']:.4f}")

    st.markdown("#### Comparación en vivo para esta propiedad según familia de algoritmo")
    modelos_destacados = [
        "Baseline 1: Mediana Histórica (DummyRegressor)",
        "Baseline 3: Regresión Lineal Múltiple (36 num.)",
        "Ridge (alpha=20.0)",
        "Lasso (alpha=100.0)",
        "Random Forest (200 árb., sin límite)",
        "Gradient Boosting Optimizado (300 árb., lr=0.05)",
        "Lasso + log1p(SalePrice) (alpha=0.0005)",
        "Ensamble Híbrido Final (Voting: Lasso log1p + GBR)",
    ]
    filas_vivo = []
    for m_nom in modelos_destacados:
        pred_m = predecir_vivienda(
            modelo=artefactos["modelos"][m_nom],
            columnas_modelo=artefactos["columnas_por_modelo"][m_nom],
            valores_base=artefactos["valores_base"],
            parametros_ui=parametros_ui,
        )
        f_m = df_resultados[df_resultados["Modelo"] == m_nom].iloc[0]
        filas_vivo.append(
            {
                "Modelo": m_nom,
                "Predicción (USD)": f"${pred_m:,.0f}",
                "Intervalo (± MAE)": f"${max(0.0, pred_m - f_m['MAE_Test']):,.0f} – ${pred_m + f_m['MAE_Test']:,.0f}",
                "MAE Test": f"${f_m['MAE_Test']:,.0f}",
                "RMSE Test": f"${f_m['RMSE_Test']:,.0f}",
                "R² Test": f"{f_m['R2_Test']:.4f}",
            }
        )
    df_vivo = pd.DataFrame(filas_vivo)
    st.dataframe(df_vivo, width="stretch", hide_index=True)

    ficha_csv = df_vivo.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar reporte de esta tasación (CSV)",
        data=ficha_csv,
        file_name=f"tasacion_{neighborhood}_{int(gr_liv_area)}sqft.csv",
        mime="text/csv",
    )

with tab_comparacion:
    st.subheader("Evaluación Histórica: Avance 1 → Avance 2 → Entrega Final")
    st.write(
        f"Partición reproducible (`random_state={RANDOM_STATE}`): "
        f"**{artefactos['n_train']}** entrenamiento (60%), "
        f"**{artefactos['n_val']}** validación (20%) y "
        f"**{artefactos['n_test']}** prueba intacta (20%, idéntica a Avance 1 y 2) + CV {CV_FOLDS}-fold."
    )

    tabla_fmt = df_resultados[
        [
            "Modelo",
            "Familia",
            "Configuración",
            "MAE_Val",
            "MAE_CV_5Fold",
            "MAE_Test",
            "RMSE_Test",
            "R2_Test",
        ]
    ].copy()
    for col_m in ["MAE_Val", "MAE_CV_5Fold", "MAE_Test", "RMSE_Test"]:
        tabla_fmt[col_m] = tabla_fmt[col_m].map(lambda v: f"${v:,.0f}")
    tabla_fmt["R2_Test"] = tabla_fmt["R2_Test"].map(lambda v: f"{v:.4f}")

    st.dataframe(tabla_fmt, width="stretch", hide_index=True)

    st.markdown("#### Reducción progresiva del Error Medio Absoluto (MAE en Prueba, USD)")
    st.bar_chart(df_resultados.set_index("Modelo")[["MAE_Test"]])

with tab_critico:
    st.subheader("Importancia de Variables, Mitigación log1p y Outliers")
    df_imp = obtener_importancia_variables(
        artefactos["modelos"][modelo_seleccionado], top_n=12
    )
    if df_imp is not None:
        criterio_txt = df_imp["Criterio"].iloc[0]
        st.caption(
            f"Top 12 predictores en **{modelo_seleccionado}** — {criterio_txt}."
        )
        st.bar_chart(df_imp.set_index("Variable")[["Importancia"]])
    else:
        st.info(
            "Selecciona un modelo completo (Ridge, Lasso, Random Forest, Gradient Boosting o Ensamble Final) "
            "para visualizar su importancia de variables."
        )

    l_usd = artefactos["lasso_stats"]
    l_log = artefactos["lasso_log_stats"]
    fila_lasso_usd = df_resultados[df_resultados["Modelo"] == "Lasso (alpha=100.0)"].iloc[0]
    fila_lasso_log = df_resultados[
        df_resultados["Modelo"] == "Lasso + log1p(SalePrice) (alpha=0.0005)"
    ].iloc[0]
    st.info(
        f"**Efecto de la transformación `log1p(SalePrice)` y regularización L1:** "
        f"En escala USD directa, Lasso (`alpha=100`) conservó **{l_usd['variables_activas']}/{l_usd['total_columnas_transformadas']}** "
        f"variables (`RMSE = ${fila_lasso_usd['RMSE_Test']:,.0f}`). Al modelar `log1p(SalePrice)` con `Lasso (alpha=0.0005)`, "
        f"conservó **{l_log['variables_activas']}** variables y redujo el `RMSE` a **`${fila_lasso_log['RMSE_Test']:,.0f}`** (`R² = {fila_lasso_log['R2_Test']:.4f}`), "
        f"corrigiendo los errores extremos de propiedades costosas."
    )

    st.markdown("#### Top 5 mayores errores residuales en el conjunto de prueba")
    y_real = artefactos["y_test"].to_numpy()
    y_hat = artefactos["predicciones_test"][modelo_seleccionado]
    errores_abs = np.abs(y_real - y_hat)
    X_test_df: pd.DataFrame = artefactos["X_test"]

    df_err = pd.DataFrame(
        {
            "Barrio": X_test_df["Neighborhood"].values,
            "GrLivArea (sq ft)": X_test_df["GrLivArea"].values,
            "OverallQual": X_test_df["OverallQual"].values,
            "Precio Real": [f"${v:,.0f}" for v in y_real],
            "Precio Predicho": [f"${v:,.0f}" for v in y_hat],
            "Error Absoluto": errores_abs,
        }
    ).sort_values("Error Absoluto", ascending=False).head(5)
    df_err["Error Absoluto"] = df_err["Error Absoluto"].map(lambda v: f"${v:,.0f}")
    st.dataframe(df_err, width="stretch", hide_index=True)

with tab_lote:
    st.subheader("Tasación Masiva por Lote (Archivo CSV)")
    st.write(
        "Carga un archivo CSV con características de propiedades (como `test.csv` de Kaggle) "
        "o prueba inmediatamente con una muestra de `test.csv` usando el modelo activo: "
        f"**{modelo_seleccionado}**."
    )

    archivo_csv = st.file_uploader(
        "Subir archivo CSV de propiedades", type=["csv"]
    )
    usar_ejemplo = st.button("Ejecutar ejemplo con primeras 15 casas de test.csv")

    if archivo_csv is not None:
        df_lote_in = pd.read_csv(archivo_csv)
        st.session_state["lote_resultado"] = predecir_lote_csv(
            modelo=artefactos["modelos"][modelo_seleccionado],
            columnas_modelo=artefactos["columnas_por_modelo"][modelo_seleccionado],
            valores_base=artefactos["valores_base"],
            df_lote=df_lote_in,
            mae_referencia=mae_sel,
        )
    elif usar_ejemplo:
        ruta_test = BASE_DIR / "test.csv"
        if ruta_test.exists():
            df_lote_in = pd.read_csv(ruta_test).head(15)
            st.session_state["lote_resultado"] = predecir_lote_csv(
                modelo=artefactos["modelos"][modelo_seleccionado],
                columnas_modelo=artefactos["columnas_por_modelo"][modelo_seleccionado],
                valores_base=artefactos["valores_base"],
                df_lote=df_lote_in,
                mae_referencia=mae_sel,
            )
        else:
            st.warning("No se encontró 'test.csv' en la carpeta del proyecto.")

    if "lote_resultado" in st.session_state:
        df_lote_out: pd.DataFrame = st.session_state["lote_resultado"]
        st.dataframe(df_lote_out, width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Descargar tasaciones del lote (CSV)",
            data=df_lote_out.to_csv(index=False).encode("utf-8"),
            file_name="tasaciones_lote_resultado.csv",
            mime="text/csv",
        )
