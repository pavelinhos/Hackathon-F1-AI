# F1-AI · Hackathon IA PUCP 2026

Proyecto consolidado de downscaling GFS (17×13) → WRF (70×35) para RH (%), T (K), U y V (m/s). Notebook principal: [train/submission_notebook.ipynb](train/submission_notebook.ipynb).

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pavelinhos/Hackathon-F1-AI/blob/main/train/submission_notebook.ipynb)

## Estado real de la reproducción

- Selección local: **0.3873901443**, ensamble de decoder separado, 1–15 junio.
- Kaggle: **0.46409**, puesto mostrado 56, reportados por el usuario mediante captura; no es una consulta actual.
- El CSV local se conserva en `results/submission.csv`, con hash y límites de procedencia en [results/registro_submission.json](results/registro_submission.json). No hay un manifiesto final que vincule verificablemente ese CSV al score de la captura.
- **No están disponibles los tres checkpoints finales entrenados con todo train.** Los tres conservados en el paquete local son de selección (antes del 1 junio), identificados en `models/seleccion/`.
- Puede reproducirse el procedimiento y reentrenarse. Sin los pesos y el entorno finales originales no se garantiza reconstruir exactamente el mismo CSV.
- El notebook final en GitHub está limpio y sin salidas de ejecución. Los resultados históricos no se presentan como resultados nuevos.

## Estructura

```text
train/submission_notebook.ipynb   notebook principal de entrenamiento y entrega
data/                           cuatro entradas oficiales, excluidas de Git
results/                        CSV local, registro y tablas pequeñas de selección
models/                         documentación; pesos de selección en paquete local
CONTEXTO.md                     contexto para otra instancia de IA
docs/EXPERIMENTOS.md             resultados, decisiones y pendientes
docs/LIMPIEZA.json               inventario de limpieza y recuperación histórica
docs/README_plantilla_original.md instrucciones originales archivadas
docs/referencias/                PDFs originales en paquete local
reproducibilidad.json            tamaños y hashes SHA256 del paquete
tools/                          verificador y empaquetador, solo biblioteca estándar
app/                            prototipo original; aún usa modelo de relleno
REPORTE_PRODUCTO.md              estado técnico y aspectos de producto pendientes
```

## Ejecutar en otra instancia

1. Clona el repositorio o extrae el paquete portable.
2. Pon `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv` en `data/`. El paquete completo ya los incluye.
3. Desde la raíz:

```bash
python tools/verificar_proyecto.py --modo datos
python -m pip install -r requirements.txt
jupyter notebook train/submission_notebook.ipynb
```

En Colab activa GPU, sube los cuatro archivos a `sample_data/` o indica `DATA_DIR`, y ejecuta todas las celdas en orden.

| Configuración congelada | Valor |
|---|---|
| Arquitectura | encoder de 64 canales; ramas RH/T y U/V de 39 canales |
| Parámetros por modelo | 143596 |
| Semillas / épocas | 0:23, 1:21, 2:22 |
| Ensamble | media de predicciones físicas, pesos 1/3 |
| Historia | t−2,t−1,t; repetir t si falta una hora |
| Pérdida | MSE de anomalías normalizadas sin ponderación |
| AdamW | lr máximo 0.002; weight decay 0.0001; batch 32 |
| OneCycleLR | horizonte 25 épocas, detenido en la época fijada |

`RUN_TEMPORAL_CHECK=True` hace tres reentrenamientos antes del 16 junio para puntuar 16–30 junio, y otros tres con todo train para entregar. Con `False` hace solo los tres de entrega y registra que omitió la comprobación. El bloque temporal ya se consultó y no es una prueba ciega.

`QUICK=1` hace una prueba de dos épocas y produce `submission_solo_prueba.csv`, que no debe enviarse como entrega final.

## Salidas y persistencia

Se generan en `resultado_final/completo/`, relativo al directorio del kernel:

- `submission.csv`: 646800 filas, columnas id,RH,T,U,V, orden de plantilla y tres decimales.
- `modelos/submission_seed{0,1,2}.pt`: pesos finales y normalización, sin optimizador.
- Predicciones, geografía de inferencia, registro de entrenamiento, `manifiesto.json` y `requirements_ejecucion.txt`.
- ZIP de respaldo junto a la carpeta.

Los checkpoints coincidentes se reutilizan. Una semilla interrumpida a mitad se reinicia; las terminadas se recuperan si se conserva la carpeta. En Colab configura `OUTPUT_ROOT` en una carpeta persistente montada o descarga el ZIP. Guardar el notebook en GitHub no guarda sus archivos.

`requirements.txt` contiene mínimos, no un lock del entrenamiento final original. El entorno registrado del experimento de selección está en `results/seleccion/manifiesto.json`. Las versiones efectivas se guardan en cada nueva ejecución; un build CUDA/CPU de PyTorch puede requerir su índice de distribución específico.

## Verificar y transportar

```bash
python tools/verificar_proyecto.py --modo codigo
python tools/verificar_proyecto.py --modo datos
python tools/verificar_proyecto.py --modo completo
python tools/empaquetar.py --output dist/Hackaton_reproducible.zip
```

`codigo` comprueba fuentes y compilación del notebook; `datos` añade entradas, esquemas y particiones; `completo` añade CSV, pesos de selección y PDFs. Los binarios locales no se publicaron en GitHub: para el modo completo usa el paquete portable. Desde un clon sin esos archivos, puede crearse un ZIP de código con `tools/empaquetar.py --solo-codigo`.

El verificador no entrena ni envía a Kaggle.

## Producto y pendientes

`app/` se conserva porque el reto exige un producto, pero su predicción sigue siendo interpolación de relleno y no carga este ensamble. Falta integrar los pesos finales, definir usuario/producto, completar el reporte y el video. Sus descargas externas no se usan para entrenar ni para Kaggle.

Revisar el error por hora antes de otra arquitectura: en el diagnóstico histórico GFS interpolado superó a CNN en U/V a las 00 UTC. No se añadió una corrección sin validar.

## Historial

La limpieza no reescribe el historial. Los ocho notebooks útiles se restauraron en train/ con sus resultados; la versión previa completa también está en [este commit](https://github.com/pavelinhos/Hackathon-F1-AI/tree/7c82c1932b86c48adb83f204b83c9d64814ea827). Lee [docs/EXPERIMENTOS.md](docs/EXPERIMENTOS.md) y, para iniciar otra conversación, [CONTEXTO.md](CONTEXTO.md).

## Rectificacion de la limpieza

Se restauraron los ocho notebooks utiles desde GitHub, incluidas sus salidas de ejecucion. Se mantienen los datos, CSV y tres checkpoints de seleccion. La limpieza elimino tres NPZ originales de baselines y parte del respaldo experimental sin una copia completa; no se han recuperado. Los checkpoints finales no figuraban en el inventario previo ni entre los archivos borrados. Detalle y limites en docs/RECUPERACION.json. Los archivos unicos se conservaran como respaldo, no se trataran como descartables.
