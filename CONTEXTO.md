# Contexto para continuar Hackaton en otra instancia

## Objetivo y forma de trabajo

Equipo F1-AI, Hackathon IA PUCP 2026. Usuario hispanohablante, ingeniero de sistemas y analista de datos; pide criterio práctico y honesto y actuación autónoma dentro de lo autorizado. No asumir dominio de meteorología/PyTorch. Distinguir mejoras medidas de hipótesis.

Repositorio: https://github.com/pavelinhos/Hackathon-F1-AI. Notebook principal: `train/submission_notebook.ipynb`. Los datos, CSV, pesos disponibles y PDFs están en el paquete local completo, no en GitHub. Validar con `python tools/verificar_proyecto.py --modo completo`.

## Datos y convenciones

- train: X (2935,17,13,4), Y (2935,70,35,4), times; 18 feb–30 jun 2024, con huecos.
- test: X (792,17,13,4), times; 2 jul–4 ago 2024; sin Y.
- static: DEM (70,35), coordenadas GFS/WRF, variables.
- sample_submission: 646800 filas = 264 instantes × 70 × 35; id,RH,T,U,V.
- Orden/unidades: RH %, T K, U y V m/s. Times YYYYMMDDHH, UTC.
- GFS fila 0 norte; WRF/DEM fila 0 sur; columnas oeste→este.
- grid_sample por coordenadas, bilinear, padding zeros, align_corners=True. Grillas regulares, cobertura y orientación comprobadas.
- Solo data oficial para entrenar/entregar. Open-Meteo de app es para producto.

## Evaluación

Se puntúan solo 00,03,06,09,12,15,18,21 UTC, pero se usan todas las horas para entrenar. Score local = 1 − media(RMSE_modelo_variable / RMSE_climatología_variable). La climatología es por hora UTC y por píxel. Sus estadísticas y la normalización se ajustan solo con el entrenamiento de cada etapa.

- Selección: antes de 1 junio, 2239 horas; evaluar 1–15 junio, 120 instantes.
- Comprobación: reentrenar antes de 16 junio, 2599 horas; evaluar 16–30 junio, 112 instantes.
- Ese bloque final ya se consultó: no es un holdout prístino.
- Submission: entrenar con las 2935 horas, épocas y pesos ya fijados. No atribuirle el score de un modelo entrenado en otra partición.

## Modelo final congelado

Historia t−2,t−1,t; repetir t si falta una hora, usando timestamps. Para test puede usarse historia GFS conocida de train si es contigua, nunca WRF o horas futuras.

Encoder: 14→64→64, convoluciones 3×3 + GELU; 12 canales GFS de tres horas más seno/coseno de hora UTC. Interpolar features a WRF y concatenar DEM normalizado y ocho mapas aprendidos. Dos decoders: 73→39→39→2 (RH/T, U/V). Encoder y mapas aprendidos siguen compartidos. 143596 parámetros por modelo, frente a 143956 original.

MSE de anomalías normalizadas sin ponderación. Desnormalizar y sumar climatología antes de promediar. Semillas 0/1/2, épocas 23/21/22, pesos 1/3. AdamW lr máximo 0.002, weight decay 0.0001, batch 32. OneCycle mantiene horizonte 25 épocas aunque se detenga en 21–23; no comprimirlo al número de épocas de cada semilla.

No introducir clipping de RH, calibraciones, correcciones de rapidez ni mezcla por hora sin validar. CSV con tres decimales y exactamente el orden de IDs de la plantilla.

## Qué se probó

1. Corregir horas evaluadas: incorporado.
2. Separar selección/refit/evaluación y estadísticas por tramo: incorporado.
3. Interpolación sintética: todos OK; error máximo ~7.63e−6.
4. Historia vs hora actual: seed0 inicialmente +0.007620; con 3 semillas medias 0.361084 vs 0.361326, gana historia 1/3. No hay ventaja global robusta. Se mantuvo historia por continuidad.
5. Viento: U/V sumaban ~54% de pérdida normalizada; no estaban ignoradas. Sesgo global U/V pequeño, rapidez intensa subestimada.
6. Pérdida p90_x2: peor score en 3/3 semillas, delta medio −0.005137; descartada.
7. Ensamble compartido: 0.3836290771 vs mejor individual 0.3666672594. Gana a seed0 15/15 días; no implica significación independiente.
8. Decoder separado: ensamble 0.3873901443, delta +0.0037610672, gana 3/3 semillas y 10/15 días. RMSE vectorial intenso mejora 0.835%, RMSE rapidez intensa empeora 1.025%, sesgo ~−2.06 m/s. Mejor score, extremos sin resolver.
9. Kaggle reportado por captura: 0.46409, posición mostrada 56. Otra captura: líder 0.53397, octavo 0.51528. Son observaciones históricas del usuario, no consulta actual. No deducir arquitectura rival del ranking.

Tablas precisas: `results/seleccion/`. Evidencia original ejecutada: commit `7c82c1932b86c48adb83f204b83c9d64814ea827` en GitHub; las celdas iniciales del decoder se reejecutaron después de las tablas y usaron controles históricos, por lo que no se certifica un entorno único.

## Disponibilidad y trazabilidad

El CSV local conservado es `results/submission.csv`, SHA256 `f2782bf269945888f1d9d3949e615a83809b2ad754be68c7a1584864c2ce601f`. Su formato se verifica. **No existe manifiesto final que vincule ese hash al score 0.46409.**

Los tres checkpoints existentes son de selección, antes del 1 junio, conservados en `models/seleccion/` del paquete completo. No son los modelos finales entrenados con todo train. Los checkpoints finales faltan. El notebook final de GitHub no tiene salidas de entrenamiento.

No se conoce el entorno exacto de la ejecución final. El manifiesto del experimento de decoder registra Python 3.13.18, NumPy 2.4.6, Torch 2.14.1+cpu; ese dato no certifica el entorno final. Requirements expresa mínimos; el notebook guarda versiones efectivas en próximas ejecuciones. Se puede reproducir el procedimiento, no prometer CSV idéntico bit a bit.

## Reproducción

Ver README. Cuatro entradas oficiales bastan para el notebook; no depende de los NPZ experimentales eliminados. `RUN_TEMPORAL_CHECK=True` incluye 3 modelos temporales y 3 de entrega; False hace solo 3 de entrega. `QUICK=1` produce únicamente un CSV de prueba.

Los nuevos checkpoints incluyen firma, normalización y entorno y no guardan optimizador. Guardar CSV, tres pesos finales, manifiesto, requirements_ejecucion y ZIP juntos. Conservar OUTPUT_ROOT para recuperar semillas terminadas.

## Pendientes

- Recuperar/regenerar checkpoints finales y vincular hash del CSV con la entrega mediante manifiesto.
- Comprobar otro periodo antes de afirmar generalización; no elegir pesos/épocas mirando el bloque final.
- Diagnóstico por hora: a 00 UTC GFS interpolado U/V RMSE 0.3665/0.3165, CNN 1.0268/0.7719; en otras horas CNN fue mejor. Posible inicialización WRF, no demostrada. No hay regla de sustitución validada.
- Mantener 0.46409 como referencia reportada; no ajustar solo al leaderboard.
- Producto, usuario, propuesta y video pendientes. App original usa interpolación de relleno y no el modelo final.
- U-Net pequeña, residual GFS, relieve más rico, ConvLSTM, atención y más historia quedaron como ideas; no presentar como implementadas.
- Los experimentos se restauraron en la version activa y tambien siguen en el historial. Los binarios redundantes locales se eliminaron tras conservar tablas y tres pesos disponibles. Ver `docs/LIMPIEZA.json`.

## Correccion posterior a la limpieza

El usuario indico que no debian eliminarse archivos necesarios. Se restauraron en train/ ocho notebooks utiles con sus salidas desde el historial; conservarlos como evidencia. La limpieza fue demasiado amplia: tres NPZ originales de baselines y parte del ZIP experimental siguen sin recuperarse. No confundir esa perdida con checkpoints finales: no figuraban en el inventario anterior. Preservar archivos unicos y respaldos. Ver docs/RECUPERACION.json para el estado auditado.
