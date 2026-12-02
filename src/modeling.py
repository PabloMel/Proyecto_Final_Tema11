"""Módulo central de ingeniería de variables, entrenamiento y evaluación (Entrega Final).

Integra variables numéricas y categóricas (incluyendo ubicación/barrio), crea
variables derivadas de dominio inmobiliario sin fuga de datos mediante Pipeline y
ColumnTransformer, evalúa baselines, regularización Ridge/Lasso, ensambles de
árboles (Random Forest y Gradient Boosting), mitigación de asimetría mediante
transformación logarítmica log1p(SalePrice) y un ensamble híbrido VotingRegressor,
bajo partición Entrenamiento / Validación / Prueba y Validación Cruzada 5-fold.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20       # 20% prueba intacta (n=292, idéntica a Avance 1)
VAL_REL_SIZE = 0.25    # 25% del 80% restante = 20% validación (60/20/20 global)
CV_FOLDS = 5

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "train.csv"

# Nombres descriptivos de los 25 barrios reales de Ames (Iowa) en el dataset
NOMBRES_BARRIOS: dict[str, str] = {
    "Blmngtn": "Bloomington Heights",
    "Blueste": "Bluestem",
    "BrDale": "Briardale",
    "BrkSide": "Brookside",
    "ClearCr": "Clear Creek",
    "CollgCr": "College Creek",
    "Crawfor": "Crawford",
    "Edwards": "Edwards",
    "Gilbert": "Gilbert",
    "IDOTRR": "Iowa DOT & Rail Road",
    "MeadowV": "Meadow Village",
    "Mitchel": "Mitchell",
    "NAmes": "North Ames",
    "NPkVill": "Northpark Villa",
    "NWAmes": "Northwest Ames",
    "NoRidge": "Northridge",
    "NridgHt": "Northridge Heights",
    "OldTown": "Old Town",
    "SWISU": "South & West of Iowa State Univ.",
    "Sawyer": "Sawyer",
    "SawyerW": "Sawyer West",
    "Somerst": "Somerset",
    "StoneBr": "Stone Brook",
    "Timber": "Timberland",
    "Veenker": "Veenker",
}


def cargar_datos(ruta: Path = DATA_PATH) -> pd.DataFrame:
    """Carga el archivo train.csv verificando su existencia."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró el archivo de datos en '{ruta}'. "
            "Asegúrate de incluir 'train.csv' en la carpeta del proyecto."
        )
    return pd.read_csv(ruta)


def agregar_variables_ingenieria(df_in: pd.DataFrame) -> pd.DataFrame:
    """Crea variables inmobiliarias compuestas dentro del Pipeline (sin data leakage)."""
    d = df_in.copy()
    bsmt = d["TotalBsmtSF"].fillna(0)
    flr1 = d["1stFlrSF"].fillna(0)
    flr2 = d["2ndFlrSF"].fillna(0)
    d["TotalSF"] = bsmt + flr1 + flr2

    yr_sold = d["YrSold"].fillna(2008)
    yr_built = d["YearBuilt"].fillna(1973)
    yr_remod = d["YearRemodAdd"].fillna(yr_built)
    d["HouseAge"] = (yr_sold - yr_built).clip(lower=0)
    d["RemodAge"] = (yr_sold - yr_remod).clip(lower=0)

    d["TotalBath"] = (
        d["FullBath"].fillna(0)
        + 0.5 * d["HalfBath"].fillna(0)
        + d["BsmtFullBath"].fillna(0)
        + 0.5 * d["BsmtHalfBath"].fillna(0)
    )
    return d


def resumen_exploratorio(df: pd.DataFrame) -> dict[str, Any]:
    """Retorna estadísticas descriptivas del dataset y distribución de SalePrice."""
    target = df["SalePrice"]
    cols_predictoras = [c for c in df.columns if c not in ("Id", "SalePrice")]
    num_cols = df[cols_predictoras].select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in cols_predictoras if c not in num_cols]

    return {
        "n_registros": int(df.shape[0]),
        "n_columnas_totales": int(df.shape[1]),
        "n_predictoras": len(cols_predictoras),
        "n_numericas": len(num_cols),
        "n_categoricas": len(cat_cols),
        "total_nulos": int(df.isna().sum().sum()),
        "cols_con_nulos": int((df.isna().sum() > 0).sum()),
        "saleprice_media": float(target.mean()),
        "saleprice_mediana": float(target.median()),
        "saleprice_std": float(target.std()),
        "saleprice_min": float(target.min()),
        "saleprice_q1": float(target.quantile(0.25)),
        "saleprice_q3": float(target.quantile(0.75)),
        "saleprice_max": float(target.max()),
        "saleprice_asimetria": float(target.skew()),
    }


def _crear_preprocesador_completo(
    num_cols_eng: list[str], cat_cols_eng: list[str]
) -> Pipeline:
    """Construye el Pipeline de ingeniería de variables + ColumnTransformer heterogéneo."""
    transformador_columnas = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols_eng,
            ),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="constant", fill_value="Missing"),
                        ),
                        (
                            "ohe",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                cat_cols_eng,
            ),
        ]
    )
    return Pipeline(
        [
            ("ingenieria", FunctionTransformer(agregar_variables_ingenieria, validate=False)),
            ("columnas", transformador_columnas),
        ]
    )


def _construir_catalogo_modelos(
    all_cols: list[str],
    num_cols_raw: list[str],
    num_cols_eng: list[str],
    cat_cols_eng: list[str],
) -> list[dict[str, Any]]:
    """Define los 3 baselines de Avance 1, los 7 modelos de Avance 2 y los 2 modelos finales."""
    lasso_log_pipe = Pipeline(
        [
            ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=Lasso(
                        alpha=0.0005,
                        max_iter=5000,
                        tol=1e-3,
                        random_state=RANDOM_STATE,
                    ),
                    func=np.log1p,
                    inverse_func=np.expm1,
                ),
            ),
        ]
    )
    gbr_opt_pipe = Pipeline(
        [
            ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    voting_pipe = VotingRegressor(
        estimators=[
            (
                "lasso_log",
                Pipeline(
                    [
                        ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                        (
                            "model",
                            TransformedTargetRegressor(
                                regressor=Lasso(
                                    alpha=0.0005,
                                    max_iter=5000,
                                    tol=1e-3,
                                    random_state=RANDOM_STATE,
                                ),
                                func=np.log1p,
                                inverse_func=np.expm1,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "gbr_opt",
                Pipeline(
                    [
                        ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                        (
                            "model",
                            GradientBoostingRegressor(
                                n_estimators=300,
                                learning_rate=0.05,
                                max_depth=3,
                                subsample=0.8,
                                random_state=RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )
    return [
        {
            "nombre": "Baseline 1: Mediana Histórica (DummyRegressor)",
            "familia": "Baseline",
            "config": "strategy='median'",
            "columnas": num_cols_raw,
            "pipeline": Pipeline([("model", DummyRegressor(strategy="median"))]),
        },
        {
            "nombre": "Baseline 2: Regresión Lineal Simple (GrLivArea)",
            "familia": "Baseline",
            "config": "1 var. numérica (fit_intercept=True)",
            "columnas": ["GrLivArea"],
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            ),
        },
        {
            "nombre": "Baseline 3: Regresión Lineal Múltiple (36 num.)",
            "familia": "Baseline",
            "config": "36 vars. numéricas sin regularizar",
            "columnas": num_cols_raw,
            "pipeline": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", LinearRegression()),
                ]
            ),
        },
        {
            "nombre": "Ridge (alpha=1.0)",
            "familia": "Regularizado L2",
            "config": "79 vars. + 4 ing. | alpha=1.0",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    ("model", Ridge(alpha=1.0, random_state=RANDOM_STATE)),
                ]
            ),
        },
        {
            "nombre": "Ridge (alpha=20.0)",
            "familia": "Regularizado L2",
            "config": "79 vars. + 4 ing. | alpha=20.0",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    ("model", Ridge(alpha=20.0, random_state=RANDOM_STATE)),
                ]
            ),
        },
        {
            "nombre": "Lasso (alpha=100.0)",
            "familia": "Regularizado L1",
            "config": "79 vars. + 4 ing. | alpha=100.0",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    (
                        "model",
                        Lasso(
                            alpha=100.0,
                            max_iter=5000,
                            tol=1e-3,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "nombre": "Random Forest (100 árb., max_depth=10)",
            "familia": "Ensamble Bagging",
            "config": "n_estimators=100, max_depth=10",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=100,
                            max_depth=10,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        {
            "nombre": "Random Forest (200 árb., sin límite)",
            "familia": "Ensamble Bagging",
            "config": "n_estimators=200, max_depth=None",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=200,
                            max_depth=None,
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        {
            "nombre": "Gradient Boosting (100 árb., lr=0.10)",
            "familia": "Ensamble Boosting",
            "config": "n_estimators=100, lr=0.10, depth=3",
            "columnas": all_cols,
            "pipeline": Pipeline(
                [
                    ("prep", _crear_preprocesador_completo(num_cols_eng, cat_cols_eng)),
                    (
                        "model",
                        GradientBoostingRegressor(
                            n_estimators=100,
                            learning_rate=0.10,
                            max_depth=3,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "nombre": "Gradient Boosting Optimizado (300 árb., lr=0.05)",
            "familia": "Ensamble Boosting",
            "config": "n_estimators=300, lr=0.05, depth=3, subsample=0.8",
            "columnas": all_cols,
            "pipeline": gbr_opt_pipe,
        },
        {
            "nombre": "Lasso + log1p(SalePrice) (alpha=0.0005)",
            "familia": "Mitigación Asimetría (Final)",
            "config": "log1p(y) + Lasso L1 alpha=0.0005",
            "columnas": all_cols,
            "pipeline": lasso_log_pipe,
        },
        {
            "nombre": "Ensamble Híbrido Final (Voting: Lasso log1p + GBR)",
            "familia": "Ensamble Híbrido (Final)",
            "config": "50% Lasso log1p + 50% GBR Opt.",
            "columnas": all_cols,
            "pipeline": voting_pipe,
        },
    ]


def entrenar_y_evaluar_modelos(df: pd.DataFrame) -> dict[str, Any]:
    """Ejecuta el flujo completo de Entrega Final (60/20/20 + CV 5-fold + evaluación Test)."""
    all_cols = [c for c in df.columns if c not in ("Id", "SalePrice")]
    X = df[all_cols]
    y = df["SalePrice"]

    # 1. Separar 20% prueba intacta (mismas 292 propiedades de Avance 1)
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    # 2. Separar el 80% de desarrollo en 60% entrenamiento (876) y 20% validación (292)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=VAL_REL_SIZE, random_state=RANDOM_STATE
    )

    num_cols_raw = X_train_full.select_dtypes(include=[np.number]).columns.tolist()
    muestra_eng = agregar_variables_ingenieria(X_train_full.iloc[:5])
    num_cols_eng = muestra_eng.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols_eng = [c for c in muestra_eng.columns if c not in num_cols_eng]

    # Valores representativos calculados SOLO sobre X_train_full para inferencia en UI
    valores_base: dict[str, Any] = {}
    for col in all_cols:
        if col in num_cols_raw:
            valores_base[col] = float(X_train_full[col].median())
        else:
            moda = X_train_full[col].dropna().mode()
            valores_base[col] = str(moda.iloc[0]) if not moda.empty else "Missing"

    # Mediana histórica de SalePrice por barrio (solo en X_train_full) para orientar en la UI
    df_barrios = (
        pd.DataFrame({"Neighborhood": X_train_full["Neighborhood"], "SalePrice": y_train_full})
        .groupby("Neighborhood", as_index=False)["SalePrice"]
        .agg(mediana="median", cantidad="count")
        .sort_values("mediana", ascending=False)
    )
    df_barrios["nombre_legible"] = df_barrios["Neighborhood"].map(
        lambda k: f"{k} — {NOMBRES_BARRIOS.get(k, k)} (mediana ${df_barrios.loc[df_barrios['Neighborhood'] == k, 'mediana'].iloc[0]:,.0f})"
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    resultados = []
    modelos_entrenados: dict[str, Pipeline] = {}
    columnas_por_modelo: dict[str, list[str]] = {}
    predicciones_test: dict[str, np.ndarray] = {}

    catalogo = _construir_catalogo_modelos(
        all_cols, num_cols_raw, num_cols_eng, cat_cols_eng
    )

    for spec in catalogo:
        nombre = spec["nombre"]
        cols = spec["columnas"]
        pipe = spec["pipeline"]

        # Evaluación en partición explícita Entrenamiento (60%) -> Validación (20%)
        pipe.fit(X_train[cols], y_train)
        y_val_pred = pipe.predict(X_val[cols])
        mae_val = float(mean_absolute_error(y_val, y_val_pred))
        rmse_val = float(np.sqrt(mean_squared_error(y_val, y_val_pred)))
        r2_val = float(r2_score(y_val, y_val_pred))

        # Validación cruzada 5-fold sobre el conjunto de desarrollo (80%)
        cv_scores = cross_validate(
            pipe, X_train_full[cols], y_train_full, cv=cv, scoring=scoring
        )

        # Reentrenamiento sobre el 80% de desarrollo y evaluación única en Prueba (20%)
        pipe.fit(X_train_full[cols], y_train_full)
        y_test_pred = pipe.predict(X_test[cols])

        mae_test = float(mean_absolute_error(y_test, y_test_pred))
        rmse_test = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
        r2_test = float(r2_score(y_test, y_test_pred))

        resultados.append(
            {
                "Modelo": nombre,
                "Familia": spec["familia"],
                "Configuración": spec["config"],
                "MAE_Val": mae_val,
                "RMSE_Val": rmse_val,
                "R2_Val": r2_val,
                "MAE_CV_5Fold": float(-cv_scores["test_mae"].mean()),
                "RMSE_CV_5Fold": float(-cv_scores["test_rmse"].mean()),
                "R2_CV_5Fold": float(cv_scores["test_r2"].mean()),
                "MAE_Test": mae_test,
                "RMSE_Test": rmse_test,
                "R2_Test": r2_test,
            }
        )
        modelos_entrenados[nombre] = pipe
        columnas_por_modelo[nombre] = cols
        predicciones_test[nombre] = y_test_pred

    df_res = pd.DataFrame(resultados)
    mejor_fila = df_res.sort_values("MAE_Test", ascending=True).iloc[0]
    mejor_modelo_nombre = str(mejor_fila["Modelo"])
    mejor_rmse_fila = df_res.sort_values("RMSE_Test", ascending=True).iloc[0]
    mejor_rmse_nombre = str(mejor_rmse_fila["Modelo"])

    # Estadísticas de selección L1 en Lasso (escala USD vs. escala log1p)
    modelo_lasso = modelos_entrenados["Lasso (alpha=100.0)"].named_steps["model"]
    lasso_total_vars = int(len(modelo_lasso.coef_))
    lasso_vars_activas = int(np.sum(np.abs(modelo_lasso.coef_) > 1e-6))
    lasso_vars_cero = lasso_total_vars - lasso_vars_activas

    modelo_lasso_log = modelos_entrenados[
        "Lasso + log1p(SalePrice) (alpha=0.0005)"
    ].named_steps["model"].regressor_
    lasso_log_total = int(len(modelo_lasso_log.coef_))
    lasso_log_activas = int(np.sum(np.abs(modelo_lasso_log.coef_) > 1e-6))
    lasso_log_cero = lasso_log_total - lasso_log_activas

    return {
        "resultados": df_res,
        "mejor_modelo_nombre": mejor_modelo_nombre,
        "mejor_rmse_nombre": mejor_rmse_nombre,
        "modelos": modelos_entrenados,
        "columnas_por_modelo": columnas_por_modelo,
        "valores_base": valores_base,
        "barrios_info": df_barrios,
        "X_test": X_test,
        "y_test": y_test,
        "predicciones_test": predicciones_test,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_train_full": int(len(X_train_full)),
        "n_test": int(len(X_test)),
        "lasso_stats": {
            "total_columnas_transformadas": lasso_total_vars,
            "variables_activas": lasso_vars_activas,
            "variables_anuladas_a_cero": lasso_vars_cero,
        },
        "lasso_log_stats": {
            "total_columnas_transformadas": lasso_log_total,
            "variables_activas": lasso_log_activas,
            "variables_anuladas_a_cero": lasso_log_cero,
        },
        "resumen_datos": resumen_exploratorio(df),
    }


# Alias de compatibilidad
entrenar_y_evaluar_baselines = entrenar_y_evaluar_modelos


def _extraer_vector_importancia(pipeline: Pipeline) -> tuple[list[str], np.ndarray, str] | None:
    """Extrae nombres de columnas transformadas y vector normalizado de importancia."""
    if not hasattr(pipeline, "named_steps") or "prep" not in pipeline.named_steps:
        return None

    ct: ColumnTransformer = pipeline.named_steps["prep"].named_steps["columnas"]
    modelo = pipeline.named_steps["model"]
    if isinstance(modelo, TransformedTargetRegressor):
        modelo = modelo.regressor_

    nombres_num = list(ct.transformers_[0][2])
    ohe: OneHotEncoder = ct.transformers_[1][1].named_steps["ohe"]
    cols_cat_orig = list(ct.transformers_[1][2])
    nombres_cat = list(ohe.get_feature_names_out(cols_cat_orig))
    nombres_totales = nombres_num + nombres_cat

    if hasattr(modelo, "feature_importances_"):
        importancias = np.asarray(modelo.feature_importances_, dtype=float)
        tipo = "Importancia relativa (reducción de impureza)"
    elif hasattr(modelo, "coef_"):
        coefs = np.abs(np.asarray(modelo.coef_, dtype=float))
        suma = coefs.sum()
        importancias = coefs / suma if suma > 0 else coefs
        tipo = "Peso absoluto normalizado (|coef| estandarizado)"
    else:
        return None

    return nombres_totales, importancias, tipo


def obtener_importancia_variables(
    pipeline: Pipeline | VotingRegressor, top_n: int = 12
) -> pd.DataFrame | None:
    """Extrae el Top-N de variables más influyentes para pipelines o VotingRegressor."""
    if isinstance(pipeline, VotingRegressor):
        vectores = []
        nombres_ref = None
        for est in pipeline.estimators_:
            res = _extraer_vector_importancia(est)
            if res is None:
                return None
            nombres_ref = res[0]
            vectores.append(res[1])
        importancias = np.mean(vectores, axis=0)
        tipo = "Importancia promedio híbrida (50% |coef| Lasso log1p + 50% GBR)"
        nombres_totales = nombres_ref or []
    else:
        res = _extraer_vector_importancia(pipeline)
        if res is None:
            return None
        nombres_totales, importancias, tipo = res

    df_imp = (
        pd.DataFrame(
            {
                "Variable": nombres_totales,
                "Importancia": importancias,
                "Criterio": tipo,
            }
        )
        .sort_values("Importancia", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return df_imp


def construir_entrada_usuario(
    valores_base: dict[str, Any], parametros_ui: dict[str, Any]
) -> dict[str, Any]:
    """Combina los controles de la interfaz con valores base coherentes en superficie."""
    fila = dict(valores_base)
    fila.update(parametros_ui)

    # Mantener coherencia física entre GrLivArea y 1stFlrSF + 2ndFlrSF
    if "GrLivArea" in parametros_ui:
        gr_liv = float(parametros_ui["GrLivArea"])
        base_1st = float(valores_base.get("1stFlrSF", 1087.0))
        base_2nd = float(valores_base.get("2ndFlrSF", 0.0))
        suma_pisos_base = base_1st + base_2nd
        if suma_pisos_base > 0:
            prop_1st = base_1st / suma_pisos_base
            fila["1stFlrSF"] = round(gr_liv * prop_1st, 1)
            fila["2ndFlrSF"] = round(gr_liv * (1.0 - prop_1st), 1)
        else:
            fila["1stFlrSF"] = gr_liv
            fila["2ndFlrSF"] = 0.0

    # Si el año de remodelación quedó anterior al año de construcción, ajustarlo
    if float(fila.get("YearRemodAdd", 1994)) < float(fila.get("YearBuilt", 1973)):
        fila["YearRemodAdd"] = fila["YearBuilt"]

    return fila


def predecir_vivienda(
    modelo: Pipeline | VotingRegressor,
    columnas_modelo: list[str],
    valores_base: dict[str, Any],
    parametros_ui: dict[str, Any],
) -> float:
    """Genera la predicción en USD para una propiedad configurada por el usuario."""
    fila_completa = construir_entrada_usuario(valores_base, parametros_ui)
    registro = {col: fila_completa[col] for col in columnas_modelo}
    df_entrada = pd.DataFrame([registro], columns=columnas_modelo)
    return float(modelo.predict(df_entrada)[0])


def predecir_lote_csv(
    modelo: Pipeline | VotingRegressor,
    columnas_modelo: list[str],
    valores_base: dict[str, Any],
    df_lote: pd.DataFrame,
    mae_referencia: float,
) -> pd.DataFrame:
    """Genera tasaciones masivas en USD para un DataFrame cargado desde CSV."""
    df_prep = df_lote.copy()
    for col in columnas_modelo:
        if col not in df_prep.columns:
            df_prep[col] = valores_base[col]
        else:
            df_prep[col] = df_prep[col].fillna(valores_base[col])

    preds = np.asarray(modelo.predict(df_prep[columnas_modelo]), dtype=float)
    salida = pd.DataFrame()
    salida["Id"] = df_lote["Id"].values if "Id" in df_lote.columns else np.arange(1, len(df_lote) + 1)
    for col_ctx in ("Neighborhood", "GrLivArea", "OverallQual", "YearBuilt"):
        if col_ctx in df_lote.columns:
            salida[col_ctx] = df_lote[col_ctx].values
    salida["SalePrice_Estimado_USD"] = np.round(preds, 0).astype(int)
    salida["Limite_Inferior_MAE"] = np.maximum(0, np.round(preds - mae_referencia, 0)).astype(int)
    salida["Limite_Superior_MAE"] = np.round(preds + mae_referencia, 0).astype(int)
    return salida
