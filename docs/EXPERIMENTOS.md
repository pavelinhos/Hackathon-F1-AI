# Experimentos y decisiones

Resultados de selección 1–15 junio, salvo indicación. No son una evaluación independiente del entrenamiento final.

| Prueba | Evidencia | Decisión |
|---|---|---|
| Horas Kaggle | Puntuar 00,03,…,21 UTC; todas las horas para entrenar | Incorporado |
| Partición temporal | Selección 2239/120; refit/evaluación 2599/112 | Incorporado; bloque final ya consultado |
| Interpolación sintética | Latitud 9.54e−7, longitud 7.63e−6, constante 5.96e−8; cobertura/orientación OK | Conservar |
| Historia, seed0 | 0.366660 vs 0.359040 | Repetir con más semillas |
| Historia, 3 semillas | Media 0.361084 vs 0.361326 sin historia; gana 1/3 | Sin ventaja global robusta; mantener continuidad |
| p90_x2 | Media 0.355947 vs 0.361084; peor en 3/3; delta −0.005137 | Descartar |
| Ensamble compartido | 0.3836290771 vs mejor individual 0.3666672594 | Conservar promedio físico |
| Decoder separado | 143596 vs 143956 parámetros; 0.3873901443; delta +0.0037610672; gana 3/3 y 10/15 días | Configuración del notebook final |
| Kaggle (captura del usuario) | 0.46409; posición mostrada 56 | Referencia reportada, no comparación directa con selección |

Las tablas de ensambles recalculan todo en float64; los logs previos float32 difieren en últimas cifras. Se promedian predicciones, no scores ni pesos.

## Viento intenso

P90 train antes del 1 junio = 6.16452694 m/s. En selección: 32802/294000 puntos intensos (~11.16%). U/V aportaban ~54% de la pérdida normalizada y tenían pequeño sesgo global; no estaban ignoradas.

| Ensamble | Compartido | Separado |
|---|---:|---:|
| RMSE vectorial general | 2.228075 | 2.209963 |
| RMSE vectorial intenso | 3.782192 | 3.750603 |
| RMSE rapidez intensa | 3.045126 | 3.076338 |
| Sesgo rapidez intensa | −2.058556 | −2.060115 |

La mejora vectorial no corrige la magnitud intensa. Correlación de errores entre semillas compartidas: ~0.90–0.92 en viento.

A 00 UTC, GFS interpolado U/V RMSE 0.3665/0.3165 frente a CNN 1.0268/0.7719. En otras horas CNN fue mejor. Falta validar la señal en otro periodo; no se añadió una regla de sustitución a la entrega.

## Fuentes

Tablas precisas y manifiesto: `results/seleccion/`. Controles históricos y celdas iniciales reejecutadas impiden certificar un único entorno para la comparación. Semillas, días y píxeles correlacionados no son pruebas estadísticas independientes.

Notebooks originales ejecutados: [commit previo](https://github.com/pavelinhos/Hackathon-F1-AI/tree/7c82c1932b86c48adb83f204b83c9d64814ea827/train). Inventario de blobs: `docs/LIMPIEZA.json`.

Otra captura del usuario mostraba líder 0.53397 y puesto 8 con 0.51528: brechas de 0.06988 y 0.05119 respecto a F1-AI. No se consultó el leaderboard actual.

## Recuperacion posterior

Los ocho notebooks utiles se restauraron en train/ desde el historial, con sus salidas. Las predicciones NPZ originales eliminadas no se han recuperado; el resumen numerico no las sustituye. Mantener estos notebooks y los respaldos disponibles. Ver RECUPERACION.json.
