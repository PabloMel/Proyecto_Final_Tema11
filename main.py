"""Script principal de consola para la Entrega Final (Tema 11).

Ejecuta la exploración completa del dataset House Prices (Kaggle), compara los
12 modelos a lo largo de los 3 hitos del semestre (Baselines Avance 1, Regularización
y Ensambles Avance 2, y Mitigación de Asimetría log1p + Ensamble Híbrido Final)
bajo partición 60/20/20 + Validación Cruzada 5-fold sin fuga de datos.
"""

from src.modeling import (
    CV_FOLDS,
    RANDOM_STATE,
    cargar_datos,
    entrenar_y_evaluar_modelos,
    obtener_importancia_variables,
)


def imprimir_resumen_datos(resumen: dict, artefactos: dict) -> None:
    """Imprime las dimensiones del dataset y el esquema de partición sin fuga."""
    print("\n" + "=" * 100)
    print(f"{'ENTREGA FINAL — EXPLORACIÓN Y ESQUEMA DE VALIDACIÓN (House Prices, Kaggle)':^100}")
    print("=" * 100)
    print(
        f"Registros: {resumen['n_registros']:,} | Predictores originales: {resumen['n_predictoras']} "
        f"({resumen['n_numericas']} numéricas + {resumen['n_categoricas']} categóricas) + 4 variables de ingeniería"
    )
    print(
        f"Partición (random_state={RANDOM_STATE}): {artefactos['n_train']} Entrenamiento (60%) | "
        f"{artefactos['n_val']} Validación (20%) | {artefactos['n_test']} Prueba intacta (20%) | "
        f"CV {CV_FOLDS}-fold sobre {artefactos['n_train_full']} filas"
    )
    print(
        f"Target SalePrice (USD): Media ${resumen['saleprice_media']:,.0f} | "
        f"Mediana ${resumen['saleprice_mediana']:,.0f} | "
        f"Rango ${resumen['saleprice_min']:,.0f}–${resumen['saleprice_max']:,.0f} | "
        f"Asimetría {resumen['saleprice_asimetria']:.2f}"
    )


def imprimir_tabla_modelos(artefactos: dict) -> None:
    """Imprime la tabla comparativa completa de los 12 modelos."""
    df_res = artefactos["resultados"]
    print("\n" + "=" * 100)
    print(f"{'EVOLUCIÓN COMPLETA: BASELINES -> AVANCE 2 -> MITIGACIÓN LOG1P + ENSAMBLE HÍBRIDO':^100}")
    print("=" * 100)
    print(
        f"{'Modelo':<52} | {'MAE Val':>8} | {'MAE CV':>8} | {'MAE Test':>8} | {'RMSE Test':>9} | {'R² Test':>7}"
    )
    print("-" * 100)
    for _, f in df_res.iterrows():
        nombre = str(f["Modelo"])[:52]
        print(
            f"{nombre:<52} | "
            f"${f['MAE_Val']:>7,.0f} | "
            f"${f['MAE_CV_5Fold']:>7,.0f} | "
            f"${f['MAE_Test']:>7,.0f} | "
            f"${f['RMSE_Test']:>8,.0f} | "
            f"{f['R2_Test']:>7.4f}"
        )
    print("=" * 100)


def imprimir_hallazgos_finales(artefactos: dict) -> None:
    """Resume ganancias finales, efecto log1p, sparsity L1 e importancia de variables."""
    df_res = artefactos["resultados"]
    mejor_mae_nom = artefactos["mejor_modelo_nombre"]
    mejor_rmse_nom = artefactos["mejor_rmse_nombre"]

    fila_mae = df_res[df_res["Modelo"] == mejor_mae_nom].iloc[0]
    fila_rmse = df_res[df_res["Modelo"] == mejor_rmse_nom].iloc[0]
    fila_dummy = df_res.iloc[0]
    fila_base_av1 = df_res.iloc[2]

    red_av1 = (fila_base_av1["MAE_Test"] - fila_mae["MAE_Test"]) / fila_base_av1["MAE_Test"] * 100.0
    red_dummy = (fila_dummy["MAE_Test"] - fila_mae["MAE_Test"]) / fila_dummy["MAE_Test"] * 100.0

    l_usd = artefactos["lasso_stats"]
    l_log = artefactos["lasso_log_stats"]

    print("\nRESUMEN DE HALLAZGOS FINALES:")
    print(f"  * Mejor MAE global (Prueba): {mejor_mae_nom}")
    print(
        f"    -> MAE=${fila_mae['MAE_Test']:,.0f} | RMSE=${fila_mae['RMSE_Test']:,.0f} | "
        f"R²={fila_mae['R2_Test']:.4f} (-{red_av1:.1f}% MAE vs. Avance 1, -{red_dummy:.1f}% vs. Mediana)"
    )
    print(f"  * Mejor RMSE y R² global (Prueba): {mejor_rmse_nom}")
    print(
        f"    -> MAE=${fila_rmse['MAE_Test']:,.0f} | RMSE=${fila_rmse['RMSE_Test']:,.0f} | "
        f"R²={fila_rmse['R2_Test']:.4f}"
    )
    print(
        f"  * Selección L1 (Lasso USD alpha=100 vs. Lasso log1p alpha=0.0005): "
        f"mantuvo {l_usd['variables_activas']}/{l_usd['total_columnas_transformadas']} cols. en USD "
        f"y {l_log['variables_activas']}/{l_log['total_columnas_transformadas']} cols. en escala log1p."
    )

    df_imp = obtener_importancia_variables(artefactos["modelos"][mejor_mae_nom], top_n=8)
    if df_imp is not None:
        print(f"  * Top 8 variables más influyentes ({mejor_mae_nom}):")
        for idx, r in df_imp.iterrows():
            print(f"    {idx + 1}. {r['Variable']:<24} ({r['Importancia'] * 100:5.2f}%)")
    print("=" * 100)


if __name__ == "__main__":
    print("Cargando datos y ejecutando pipeline final (Entrega Final — Tema 11)...")
    df = cargar_datos()
    artefactos = entrenar_y_evaluar_modelos(df)
    imprimir_resumen_datos(artefactos["resumen_datos"], artefactos)
    imprimir_tabla_modelos(artefactos)
    imprimir_hallazgos_finales(artefactos)
