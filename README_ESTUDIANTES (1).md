# Test 8 — Diagnóstico de fuga de información y referencia física

**Datos:** 12 vigas (`beam_id`) × 5 casos de carga, datos sintéticos; no representan simulaciones MAPDL.

Audite `pipeline_para_auditar.py` sin aceptar su código como correcto. Identifique y justifique al menos tres problemas, incluyendo la unidad de partición y el ajuste del escalamiento. Corrija el procedimiento y documente controles verificables de que las vigas de test no aparecen en train.

**Informe:** 1–2 páginas en plantilla LaTeX de Unidad 1 adaptada; tabla de problemas/causa/corrección, una comprobación reproducible, y declaración de uso de IA.

**Entrega en Moodle:** `T08_ApellidoNombre.pdf` y `T08_ApellidoNombre.zip` (fuentes LaTeX + código + datos de entrada + salidas verificables). El cuestionario de Moodle se responde aparte.

**Criterio clave:** separar por `beam_id` antes de ajustar transformaciones. No calificar por obtener el MAE más bajo.
