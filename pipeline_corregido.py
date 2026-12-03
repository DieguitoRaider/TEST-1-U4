"""
Test 8 — Corrección de fuga de información y referencia física (Euler-Bernoulli)
Autor/Equipo: [Tu Nombre / Equipo]
Curso: Ingeniería en Obras Civiles - USACH

Este script:
1. Diagnostica y demuestra el solapamiento del pipeline original (evidencia).
2. Implementa la partición agrupada por estructura (beam_id) antes de escalar.
3. Verifica mediante aserciones ejecutables que Train y Test son disjuntos.
4. Ajusta el preprocesamiento (StandardScaler) únicamente sobre Train.
5. Contrasta el modelo ML contra un baseline físico Euler-Bernoulli (sin uso de etiquetas).
6. Exporta salidas verificables (TXT y CSV) y registra versiones para trazabilidad en el ZIP.
"""

import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def baseline_euler_bernoulli_mm(X_df: pd.DataFrame, coef_apoyo: float = 48.0) -> np.ndarray:
    """
    Calcula la deflexión elástica teórica según Euler-Bernoulli de forma
    completamente independiente de las etiquetas de entrenamiento (y_train).

    Unidades de entrada:
        - L_m : Longitud de la viga [m]
        - b_m : Ancho de la sección transversal [m]
        - h_m : Altura de la sección transversal [m]
        - E_Pa: Módulo de elasticidad [Pa = N/m^2]
        - P_N : Carga puntual aplicada [N]
    Parámetro de condición de borde:
        - coef_apoyo = 48.0 -> Viga simplemente apoyada con carga puntual central
        - coef_apoyo = 3.0  -> Viga en voladizo con carga puntual en extremo libre
    Retorno:
        - Deflexión teórica en milímetros [mm]
    """
    inercia_m4 = (X_df['b_m'] * (X_df['h_m'] ** 3)) / 12.0
    delta_m = (X_df['P_N'] * (X_df['L_m'] ** 3)) / (coef_apoyo * X_df['E_Pa'] * inercia_m4)
    return (delta_m * 1000.0).to_numpy()


def main():
    # =========================================================================
    # 1. CARGA DE DATOS Y DEFINICIÓN DE VARIABLES
    # =========================================================================
    ruta_datos = 'datos_vigas_test08.csv'
    df = pd.read_csv(ruta_datos)

    columnas_x = ['L_m', 'b_m', 'h_m', 'E_Pa', 'P_N']
    X = df[columnas_x]
    y = df['delta_mm'].to_numpy()
    groups = df['beam_id'].to_numpy()

    reporte_lineas = []
    def log(texto=""):
        print(texto)
        reporte_lineas.append(texto)

    log("=====================================================================")
    log("EVIDENCIA DE AUDITORÍA Y CORRECCIÓN — TEST 8 (USACH)")
    log("=====================================================================")
    log(f"Total de registros (casos de carga): {len(df)}")
    log(f"Total de estructuras únicas (beam_id): {len(set(groups))}\n")

    # =========================================================================
    # 2. EVIDENCIA DEL FALLO EN EL PIPELINE ORIGINAL (AUDITORÍA)
    # =========================================================================
    # En el código defectuoso se dividía aleatoriamente por filas (random_state=7),
    # provocando que casos de carga de una misma viga cayeran en Train y Test.
    idx_filas = np.arange(len(df))
    idx_tr_bad, idx_te_bad = train_test_split(idx_filas, test_size=0.2, random_state=7)
    vigas_tr_bad = set(groups[idx_tr_bad])
    vigas_te_bad = set(groups[idx_te_bad])
    fuga_original = sorted(vigas_tr_bad.intersection(vigas_te_bad))

    log("--- [1] EVIDENCIA DE FUGA EN PIPELINE ORIGINAL (PARTICIÓN POR FILA) ---")
    log(f"Vigas únicas en Train (original): {len(vigas_tr_bad)}")
    log(f"Vigas únicas en Test  (original): {len(vigas_te_bad)}")
    log(f"Vigas filtradas (Train ∩ Test)  : {len(fuga_original)} -> {fuga_original}")
    log("Diagnóstico: El modelo memoriza la rigidez (EI) de vigas vistas en Train.\n")

    # =========================================================================
    # 3. PARTICIÓN CORREGIDA POR GRUPO (beam_id) Y CONTROL EJECUTABLE
    # =========================================================================
    # Se utiliza GroupShuffleSplit para aislar estructuras completas.
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train, groups_test = groups[train_idx], groups[test_idx]

    # Control verificable (Aserciones obligatorias de integridad)
    set_train = set(groups_train)
    set_test = set(groups_test)
    interseccion = set_train.intersection(set_test)

    assert len(interseccion) == 0, f"FALLO CRÍTICO: Solapamiento detectado: {interseccion}"
    assert len(set_train) + len(set_test) == len(set(groups)), "FALLO: Vigas omitidas."
    assert len(X_train) + len(X_test) == len(df), "FALLO: Filas omitidas."

    log("--- [2] CONTROL VERIFICABLE DE PARTICIÓN CORREGIDA (POR beam_id) ---")
    log(f"Filas Train: {len(X_train)} | Vigas Train ({len(set_train)}): {sorted(set_train)}")
    log(f"Filas Test : {len(X_test)} | Vigas Test  ({len(set_test)}): {sorted(set_test)}")
    log(f"Intersección (Train ∩ Test): {interseccion} -> ASSERT SUPERADO (0 FUGA)\n")

    # =========================================================================
    # 4. PREPROCESAMIENTO SIN FUGA (FIT SOLO EN TRAIN) Y MODELO ML
    # =========================================================================
    # El Pipeline asegura que StandardScaler calcule media y desviación estándar
    # EXCLUSIVAMENTE con X_train y luego transforme X_test sin reajustar.
    pipeline_ml = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', Ridge(alpha=1.0))
    ])

    pipeline_ml.fit(X_train, y_train)
    y_pred_ml = pipeline_ml.predict(X_test)

    # Extraer parámetros aprendidos del scaler solo en Train como evidencia
    scaler_ajustado = pipeline_ml.named_steps['scaler']
    df_scaler_stats = pd.DataFrame({
        'variable': columnas_x,
        'media_solo_train': scaler_ajustado.mean_,
        'std_solo_train': scaler_ajustado.scale_
    })
    df_scaler_stats.to_csv('evidencia_parametros_scaler_train.csv', index=False)

    # =========================================================================
    # 5. BASELINE FÍSICO EULER-BERNOULLI (INDEPENDIENTE DE ETIQUETAS)
    # =========================================================================
    # Nota: Verificar si la condición de borde del curso corresponde a viga
    # simplemente apoyada (coef_apoyo=48.0) o voladizo (coef_apoyo=3.0).
    COEF_CONDICION_BORDE = 48.0
    y_pred_eb = baseline_euler_bernoulli_mm(X_test, coef_apoyo=COEF_CONDICION_BORDE)

    # =========================================================================
    # 6. EVALUACIÓN COMPARATIVA Y EXPORTACIÓN DE RESULTADOS VERIFICABLES
    # =========================================================================
    mae_ml = mean_absolute_error(y_test, y_pred_ml)
    rmse_ml = root_mean_squared_error(y_test, y_pred_ml)

    mae_eb = mean_absolute_error(y_test, y_pred_eb)
    rmse_eb = root_mean_squared_error(y_test, y_pred_eb)

    tabla_resultados = pd.DataFrame([
        {
            'Metodo': 'Ridge Regression (Pipeline sin fuga)',
            'Unidad_Particion': 'beam_id (9 train / 3 test)',
            'Escalamiento': 'Solo en Train',
            'MAE_mm': round(mae_ml, 4),
            'RMSE_mm': round(rmse_ml, 4)
        },
        {
            'Metodo': f'Baseline Físico Euler-Bernoulli (k={COEF_CONDICION_BORDE})',
            'Unidad_Particion': 'N/A (Analítico sin entrenamiento)',
            'Escalamiento': 'N/A (Unidades SI -> mm)',
            'MAE_mm': round(mae_eb, 4),
            'RMSE_mm': round(rmse_eb, 4)
        }
    ])
    tabla_resultados.to_csv('evidencia_metricas_test.csv', index=False)

    log("--- [3] EVALUACIÓN EN ESTRUCTURAS NUEVAS (CONJUNTO TEST) ---")
    log(tabla_resultados.to_string(index=False))
    log("")

    # =========================================================================
    # 7. TRAZABILIDAD DEL ENTORNO Y SEMILLAS
    # =========================================================================
    log("--- [4] TRAZABILIDAD Y REPRODUCIBILIDAD ---")
    log(f"Semilla GroupShuffleSplit : 42 (test_size=0.25)")
    log(f"Python                    : {sys.version.split()[0]}")
    log(f"pandas                    : {pd.__version__}")
    log(f"numpy                     : {np.__version__}")
    log(f"scikit-learn              : {sklearn.__version__}")
    log("Archivos de evidencia generados:")
    log("  1. evidencia_reporte_auditoria.txt")
    log("  2. evidencia_parametros_scaler_train.csv")
    log("  3. evidencia_metricas_test.csv")
    log("=====================================================================")

    with open('evidencia_reporte_auditoria.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(reporte_lineas))


if __name__ == '__main__':
    main()
