# TEST 1 U4 
**Institución:** Universidad de Santiago de Chile (USACH) — Departamento de Ingeniería en Obras Civiles  
**Unidad:** Unidad 4 | Test 8  
**Autor/Equipo:** Luis Dego Mundaca Sepúlveda

## Descripción

Este repositorio contiene la auditoría de `pipeline_para_auditar.py`, su versión corregida (`pipeline_corregido.py`) y la documentación técnica asociada para modelar la deflexión elástica ($\delta$) de 12 vigas sometidas a 5 casos de carga cada una, contrastando el modelo de aprendizaje automático con un *baseline* analítico de Euler-Bernoulli.

### Correcciones Principales
* **Partición agrupada (`GroupShuffleSplit`):** Separa los datos por estructura (`beam_id`) antes de cualquier transformación, evitando que casos de carga de una misma viga aparezcan en `train` y `test`.
* **Escalamiento sin fuga (`Pipeline`):** Ajusta `StandardScaler` exclusivamente con los datos de entrenamiento (`X_train`).
* **Verificación y referencia física:** Incluye controles ejecutables (`assert` de intersección vacía $\text{Train} \cap \text{Test} = \emptyset$), trazabilidad de versiones y un *baseline* físico de Euler-Bernoulli independiente de las etiquetas.

## Estructura del Repositorio

```text
T08_ApellidoNombre/
├── README.md
├── datos_vigas_test08.csv
├── pipeline_para_auditar.py
├── pipeline_corregido.py
├── informe/
│   ├── T08_ApellidoNombre.tex
│   └── T08_ApellidoNombre.pdf
└── salidas_verificables/
    ├── evidencia_reporte_auditoria.txt
    ├── evidencia_parametros_scaler_train.csv
    └── evidencia_metricas_test.csv
```

## Requisitos y Ejecución

Requiere **Python 3.10+** con `numpy`, `pandas` y `scikit-learn`.

```bash
pip install numpy pandas scikit-learn
python pipeline_corregido.py
```

Al ejecutarse, el script valida la ausencia de solapamiento entre grupos y exporta automáticamente los archivos de evidencia en formato `.txt` y `.csv`.

## Declaración de Uso de IA

Se utilizó Inteligencia Artificial generativa (Gemini) como herramienta de apoyo para estructurar el uso de `GroupShuffleSplit` y `Pipeline` en `scikit-learn` y redactar la documentación técnica. El análisis ingenieril, verificación de unidades y validación de resultados fueron realizados por el/la estudiante.
