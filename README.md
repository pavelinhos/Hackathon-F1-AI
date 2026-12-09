# Hackathon F1 AI — downscaling GFS a WRF

## Decisión vigente: baseline como entrega oficial

La calibración escalar de viento queda **descartada** por decisión del usuario tras la ejecución revisada en el commit `00ec198a584c13e5a636df21966e6c7f18a6caab`. No se incorpora el factor `0.975` a la entrega.

La entrega de referencia es el `submission.csv` producido por `submission_notebook.ipynb`, con recorte de humedad a `[0, 100]` y viento U/V del ensamble original:

- Score temporal: **0.349301596620174**; no es score de Kaggle.
- SHA256 registrado para el CSV: `bebf27b273627c24956f856e162d005e4c1f8ffba077205328f63162da1104a0`.
- Archivo generado en Colab: `/content/drive/MyDrive/hackaton/completo/submission.csv`.

El factor experimental mejoró el score del 21–25 de junio, pero empeoró el viento intenso; del 26–30 de junio empeoró tanto el score como el viento intenso. Ambos bloques rechazaron el candidato. Los notebooks, checkpoints y salidas de referencia se conservan; el experimento permanece como antecedente y no define la entrega vigente.

## Modelo de referencia

[train/submission_notebook.ipynb](train/submission_notebook.ipynb) contiene la ejecución de referencia: CNN con ramas RH/T y U/V, tres semillas y recorte de RH a `[0, 100]` después del ensamble. Sus resultados guardados se conservan.

## Ensamble baseline + decoder compartido - listo para ejecutar

[train/shared_ensemble.ipynb](train/shared_ensemble.ipynb) es el cuaderno autónomo para probar una mezcla fija **50/50 entre familias**. Su fuente es [train/shared_ensemble.py](train/shared_ensemble.py). El baseline sigue como entrega oficial.

| Familia | Modelos | Decoder | Peso de familia |
| --- | --- | --- | ---: |
| Baseline archivado | Semillas 0, 1, 2 | Dos ramas `73→39→39→2` | 50 % |
| Shared nuevo | Semillas 0, 1, 2 | Una rama `73→64→64→4` | 50 % |

Cada familia promedia sus tres semillas con peso `1/3`; la mezcla equivale a seis modelos con peso `1/6`. Se mezclan RH/T/U/V en unidades físicas **antes del recorte de RH** y se redondea únicamente al exportar. No se ajustan pesos, épocas ni variables con estos bloques o con el leaderboard.

Shared reproduce la arquitectura histórica de 143956 parámetros (baseline: 143596), recuperada del blob `ab44323c993aeb80fac5fb4f6cae345d4ed79384`. Sus épocas se fijan en **21, 23 y 22** para semillas 0/1/2, según la selección histórica del 1–15 de junio. Las épocas del baseline separado son 23/21/22. Los nuevos shared se entrenan desde cero: las predicciones antiguas de selección no se usan como validación del 16–30 de junio ni se intenta cargar un checkpoint split en el decoder shared.

Se mantienen ventanas `[t-2,t-1,t]`, relleno con el campo actual cuando falta historia, encoder de 64, DEM y ocho mapas estáticos aprendidos, MSE de anomalías normalizadas sin ponderar, AdamW con LR máximo `0.002`, weight decay `0.0001` y batch 32. OneCycle conserva su horizonte de **25 épocas** aunque cada semilla termine antes. Se toman las normalizaciones del checkpoint baseline de la misma etapa, validado por protocolo, fechas y hashes; en validación solo se entrena antes del 16 de junio. Antes de cada entrenamiento se comprueba que el checkpoint oficial reproduzca sus predicciones guardadas.

El reporte compara baseline, shared y mezcla, globalmente, por bloque y por día. La mezcla debe mejorar el score del baseline al menos `0.0001` en **ambos bloques** (16–23 y 24–30 de junio), no empeorar RMSE de U/V y reducir el RMSE vectorial intenso, sin empeorar rapidez ni magnitud del sesgo intenso. El deterioro máximo de RH/T y viento no intenso es 1 %. El score individual de shared es diagnóstico: puede ser menor y aun así aportar a la mezcla. Junio ya fue consultado y no constituye prueba ciega ni significación estadística.

`diversidad_errores.csv` incluye correlación de residuos, producto cruzado de errores incluyendo sesgo, desacuerdo entre familias y descomposición exacta del MSE antes del recorte RH. Estos diagnósticos explican complementariedad; no seleccionan pesos. Los resultados de la mezcla se miden directamente, no se deducen promediando scores individuales.

**Ejecución:** con los cuatro datos oficiales y la carpeta `completo` del baseline (manifiesto, NPZ y seis checkpoints), ejecutar `shared_ensemble.ipynb` de arriba abajo, preferiblemente con GPU. No necesita calibración, T1, T2 ni `temporal_context.ipynb`. Se entrenan tres shared temporales; si la mezcla pasa los criterios, se entrenan tres shared full-train adicionales y se exporta `submission_ensamble_compartido_candidato.csv` por separado. La inferencia candidata utiliza seis modelos en lugar de tres, con las mismas entradas históricas del baseline.

Los archivos nuevos se guardan directamente en `ARTIFACT_DIR/experimentos_ensamble_compartido/<id>`: `resultado_ensamble.json`, protocolo, checkpoints y pérdidas, NPZ por semilla, ensambles sin recorte y con recorte, geografía y CSV global/bloques/días/diversidad. Los checkpoints compatibles permiten reanudar. Datos, modelos, predicciones y CSV oficiales se verifican por hash al terminar y no se sobrescriben. Guardar el notebook ejecutado con sus salidas para evaluar la mejora real; las pruebas de implementación no la demuestran.

```powershell
python train/shared_ensemble.py --data-dir data --artifacts resultado_final/completo
python train/shared_ensemble.py --build-notebook
python -m unittest discover -s tests -v
```

## Contexto temporal: cinco tiempos y máscara - listo para ejecutar

[train/temporal_context.ipynb](train/temporal_context.ipynb) es un cuaderno autónomo de Colab; su fuente es [train/temporal_context.py](train/temporal_context.py). Compara cuatro variantes desde los mismos checkpoints del baseline:

| Variante | Tiempos GFS | Máscara de disponibilidad | Canales de entrada |
| --- | --- | --- | ---: |
| control | `[t-2,t-1,t]` | No | 14 |
| mask | `[t-2,t-1,t]` | Dos horas históricas | 16 |
| history | `[t-6,t-3,t-2,t-1,t]` | No | 22 |
| history_mask | `[t-6,t-3,t-2,t-1,t]` | Cuatro horas históricas | 26 |

Las horas se buscan por timestamp exacto, nunca por posición de fila. Una hora ausente se rellena con el campo actual y su máscara vale cero; una disponible vale uno. Los dos canales horarios se conservan y las máscaras no se normalizan. Los canales nuevos se inicializan con pesos cero, copiando los pesos originales a sus lags correspondientes. Se comprueba que cada variante reproduzca inicialmente las predicciones del baseline.

A diferencia de T1/T2, se ajusta **toda la red**, incluyendo encoder y ambas ramas: los tiempos nuevos entrarían inutilizados si se congelara el encoder. Las cuatro variantes reciben cinco épocas, LR fijo `0.0001`, AdamW, batch 32, semillas 0/1/2 y el mismo orden de muestras. Se mantienen las normalizaciones del checkpoint y MSE de anomalías normalizadas RH/T/U/V. Solo se entrenan fechas anteriores al 16 de junio en el experimento temporal. El control también recibe ese entrenamiento, para separar su efecto del aporte de las nuevas entradas.

El candidato primario, fijado antes de ejecutar, es **history_mask**. Debe superar al baseline, al control y a mask al menos `0.0001` de score en cada bloque (16-23 y 24-30 de junio), no empeorar RMSE de U/V frente a esos tres y reducir su RMSE vectorial intenso. Frente al baseline, no debe empeorar RMSE de rapidez ni magnitud del sesgo intenso; el deterioro máximo de RH, temperatura y viento no intenso es 1 %. history sin máscara es una ablación diagnóstica y no se elige como sustituto mirando estos bloques. Junio ya fue consultado; estos criterios no son significación estadística ni prueba ciega.

Se reportan ventanas completas/incompletas y primeras seis horas del día UTC. Además se simulan por separado un reinicio diario sin caché y huecos diarios de 09:00 a 11:00 UTC: no son metadatos de descargas reales ni se usan para seleccionar el modelo. La ventana ampliada deja 70/2935 ventanas de entrenamiento incompletas, 12/792 de test y 4/264 de entrega; en la validación actual solo hay dos timestamps incompletos. Las pruebas sintéticas complementan esa evidencia escasa.

**Ejecución:** disponer de los cuatro datos oficiales y de la carpeta `completo` del baseline con manifiesto, predicciones y seis checkpoints; ejecutar `temporal_context.ipynb` de arriba abajo. No requiere ejecutar calibración, T1 ni T2, ni volver a entrenar el baseline si sus archivos ya existen. GPU recomendada: son doce ajustes temporales de la red completa y hasta tres ajustes finales adicionales.

La configuración predeterminada deja `operational_history_verified=False`. El experimento evalúa y guarda resultados aunque la disponibilidad operativa siga pendiente. Los NPZ no contienen `issue_time/model_run`: antes de habilitar esa opción debe verificarse en la app el buffer de seis horas, el momento de disponibilidad de cada campo, la política de corridas GFS y el manejo idéntico de máscaras, reinicios y huecos. Documentar esa evidencia en `operational_evidence` y revisar los diagnósticos. Pasar las métricas por sí solo no habilita entrenamiento final ni exportación.

Los resultados se guardan directamente en `ARTIFACT_DIR/experimentos_temporales/<id>`: `resultado_temporal.json`, protocolo y hashes, CSV global/bloques/historia, predicciones por semilla, máscaras de disponibilidad, ensambles y checkpoints. Cambiar únicamente la evidencia operativa o habilitar la exportación reutiliza los checkpoints temporales compatibles. Si pasa los criterios y existe evidencia operativa, se puede generar `submission_temporal_candidato.csv` por separado. **El baseline sigue como entrega oficial y sus archivos se verifican por hash al terminar.** Guardar el notebook ejecutado con sus salidas para evaluar la mejora real; las pruebas de implementación no la demuestran.

```powershell
python train/temporal_context.py --data-dir data --artifacts resultado_final/completo
```

Para regenerar el cuaderno y verificar la implementación:

```powershell
python train/temporal_context.py --build-notebook
python -m unittest discover -s tests -v
```

## T2: altura relativa del relieve — pendiente de evaluación

El baseline permanece como entrega oficial. [train/terrain_T2.ipynb](train/terrain_T2.ipynb) es el nuevo cuaderno autónomo de Colab; [train/terrain_t2.py](train/terrain_t2.py) es su fuente. T2 añade a los gradientes este/norte la altura respecto del entorno: DEM menos la media de una ventana **5x5**, incluyendo el píxel central y usando borde reflectante. En esta grilla equivale aproximadamente a un entorno de 15x15 km. No se utilizan etiquetas para derivar ni normalizar estas variables estáticas.

La comparación incluye cuatro resultados:

| Modelo | Variables adicionales | Ajuste nuevo |
| --- | --- | --- |
| Baseline archivado | Ninguna | Ninguno |
| Control pareado | Ninguna | Cinco épocas de `dec_wind` |
| T1 pareado | Dos gradientes | Cinco épocas de `dec_wind` |
| T2 | Dos gradientes y altura relativa | Cinco épocas de `dec_wind` |

Las tres variantes ajustadas parten de los mismos checkpoints, con encoder, mapas estáticos y RH/T congelados, pesos nuevos inicialmente en cero, LR fijo `0.0001`, AdamW, batch 32 y el mismo orden de muestras por semilla. T2 tiene **144,649 parámetros totales y 40,523 entrenables**. Se reconstruyen control y T1 dentro de esta ejecución para aislar el aporte de la altura relativa bajo el mismo presupuesto. No se incorporan calibración escalar ni ponderación de extremos.

Ejecutar `terrain_T2.ipynb` cuando estén disponibles los cuatro datos y la carpeta `completo` del baseline con sus seis checkpoints. **No es necesario ejecutar previamente `wind_experiments.ipynb` ni `terrain_T1.ipynb`.** Si los archivos del baseline ya existen, tampoco es necesario volver a entrenarlo. El cuaderno lee directamente la carpeta persistente de Drive y guarda sus resultados en `ARTIFACT_DIR/experimentos_T2/<identificador>`.

T2 debe mejorar el score frente al baseline, al control y a T1 al menos `0.0001` en cada bloque (16–23 y 24–30 de junio), reducir el RMSE vectorial intenso frente a los tres, no empeorar rapidez ni sesgo intenso frente al baseline y limitar a 1 % el deterioro vectorial no intenso. Los criterios son operativos: junio ya se consultó y no constituye prueba ciega. Si falla, se conserva el baseline. Si pasa, se ajustan tres ramas T2 desde los checkpoints full-train y se genera `submission_T2_candidato.csv` por separado; no se cambia automáticamente la entrega oficial.

Los reportes incluyen comparación global, bloques temporales, elevación, pendiente y posición respecto de la altura media del entorno. Los hashes de datos, checkpoints, código ejecutado y normalización se conservan; se verifican la paridad inicial, las partes congeladas y los IDs/valores de cualquier CSV candidato.

```powershell
python train/terrain_t2.py --data-dir data --artifacts resultado_final/completo
```

Después de modificar la fuente:

```powershell
python train/terrain_t2.py --build-notebook
python -m unittest discover -s tests -v
```

La implementación y sus pruebas no son una medición del modelo meteorológico real. Guardar el cuaderno ejecutado con sus salidas permitirá evaluar el resultado de T2.

## T1: gradientes del relieve — evaluado y no adoptado

### Resultado de T1 y decisión

La ejecución de T1 se conserva en el commit `ad02c67dc8530679cfe87fbc5ec38948ae25bfde`. La decisión del usuario es **mantener el baseline como entrega oficial**, sin incorporar T1 ni el control con entrenamiento adicional.

| Modelo | Score temporal global | Estado para la entrega |
| --- | ---: | --- |
| Baseline con recorte RH | 0.349301596620174 | **Oficial** |
| Control: ajuste de rama de viento sin gradientes | 0.3502362278145872 | Experimental; no adoptado |
| T1: ajuste con gradientes este/norte | 0.35025081670497915 | No adoptado |

T1 mejoró ligeramente el baseline, pero solo superó al control en `0.000014588890392` de score global. En los dos bloques su ganancia frente al control quedó por debajo del mínimo prefijado de `0.0001`. Las comprobaciones de viento intenso y no intenso sí pasaron: el rechazo se debió a una mejora adicional insuficiente, no a un deterioro general. El resultado fue `accepted=false`, `submission_status=rejected_no_export`; no se generó una entrega candidata T1.

Los resultados y los checkpoints experimentales se conservan como antecedentes. La entrega sigue siendo el archivo y SHA256 indicados arriba. Las instrucciones siguientes documentan cómo se realizó T1; no cambian la decisión vigente.

El baseline sigue siendo la entrega vigente. [train/terrain_T1.ipynb](train/terrain_T1.ipynb) implementa T1 como cuaderno autónomo para Colab; [train/terrain_t1.py](train/terrain_t1.py) es su fuente para ejecución local y regeneración. No incorpora altura relativa (T2) ni calibración escalar.

Orden de uso:

1. Ejecutar `submission_notebook.ipynb` con `RUN_TEMPORAL_CHECK=True` y `QUICK=False`, o disponer de su respaldo completo con los seis checkpoints.
2. Ejecutar `terrain_T1.ipynb`. No es necesario ejecutar `wind_experiments.ipynb`.
3. Guardar el cuaderno T1 con sus salidas para revisar los resultados. La implementación por sí sola no demuestra mejora.

En Colab, T1 monta Drive si hace falta y lee directamente `/content/drive/MyDrive/hackaton/completo`. Todos sus reportes y modelos propios se guardan en `experimentos_T1/<identificador>` dentro de esa misma carpeta persistente. No realiza extracción interactiva de ZIP ni copia carpetas. Los cuatro datos pueden permanecer en `/content`; `DATA_DIR` y `ARTIFACT_DIR` son configurables.

### Comparación controlada

| Modelo | Inicio | Parte ajustada | Características adicionales |
| --- | --- | --- | --- |
| Baseline | Checkpoint archivado | Ninguna | Ninguna |
| Control | Mismo checkpoint | Solo `dec_wind` | Ninguna |
| T1 | Mismo checkpoint | Solo `dec_wind` | Gradientes este y norte del DEM |

Los gradientes se calculan desde el DEM oficial en metros sobre metros, usando distancias geográficas y normalización por canal sobre la grilla estática conocida. Se conservan signos y orientación. No se usan etiquetas para construirlos. T1 añade 702 pesos (144,298 parámetros totales; 40,172 entrenables en la rama de viento). Los pesos de los canales nuevos comienzan en cero; sus predicciones iniciales son iguales a las del baseline.

Encoder, mapas estáticos y rama RH/T permanecen congelados. Control y T1 usan las mismas cinco épocas de ajuste, LR fijo `0.0001`, AdamW, batch 32 y el mismo orden de muestras por semilla. La pérdida sigue siendo MSE de anomalías normalizadas de U/V, sin ponderación de extremos. Las predicciones RH/T finales se toman de los NPZ del baseline para conservarlas exactamente. Los checkpoints de control/T1 tienen protocolo y directorio propios; nunca sobrescriben los originales.

La evaluación temporal parte exclusivamente de checkpoints entrenados antes del 16 de junio. T1 debe mejorar el score frente **al baseline y al control** en ambos bloques: 16–23 y 24–30 de junio. También debe reducir el RMSE vectorial desde P90 frente a ambos; no aumentar el RMSE de rapidez ni el valor absoluto del sesgo intenso frente al baseline; y limitar a 1 % el deterioro vectorial no intenso. El P90 se calcula solo con las etiquetas de entrenamiento. Junio ya se consultó durante el desarrollo: estos son criterios operativos, no prueba ciega ni significación estadística.

Si T1 se rechaza, no se genera entrega candidata. Si se acepta, se ajustan tres ramas T1 desde los checkpoints full-train y se genera `submission_T1_candidato.csv` por separado. Esto no sustituye automáticamente el baseline oficial; la transferencia a test queda por comprobar. Se verifican hashes de datos, modelos y predicciones, reconstrucción del baseline y correspondencia de IDs/valores del CSV.

Ejecución desde la raíz del repositorio (NumPy, pandas y PyTorch instalados):

```powershell
python train/terrain_t1.py --data-dir data --artifacts resultado_final/completo
```

Después de modificar la fuente, regenerar el cuaderno:

```powershell
python train/terrain_t1.py --build-notebook
python -m unittest discover -s tests -v
```

Las pruebas usan entrenamiento PyTorch real sobre datos/checkpoints sintéticos para verificar congelación, paridad inicial, gradientes, controles temporales y protección del baseline. No constituyen una nueva medición del rendimiento meteorológico real.

## Experimento de viento — antecedente descartado

Las instrucciones siguientes documentan el procedimiento experimental original. La entrega vigente es el baseline indicado arriba.

Abre [train/wind_experiments.ipynb](train/wind_experiments.ipynb) después de ejecutar el notebook de referencia con `RUN_TEMPORAL_CHECK=True`, `QUICK=False`. En Colab puede usarse la misma sesión, o extraer el respaldo `completo.zip` y configurar sus rutas. El nuevo cuaderno es autónomo; no descarga código ni necesita GPU. Requiere NumPy y pandas, además de los cuatro archivos de datos y los archivos producidos por la ejecución de referencia.

También puede ejecutarse desde la raíz del repositorio:

```powershell
python train/wind_analysis.py --data-dir data --artifacts resultado_final/completo
```

El experimento verifica hashes de los datos, protocolo, semillas, fechas y correspondencia entre las predicciones por semilla y el ensamble. Reconstruye la climatología usando únicamente train anterior al 16 de junio y exige reproducir el score temporal del manifiesto. Un respaldo antiguo sin archivos `ensamble_*_sin_recorte.npz` debe regenerarse con la versión que incorpora el recorte de RH.

### Diagnósticos

- RMSE de U/V, vector y rapidez; sesgo de rapidez; error angular y cantidad de direcciones válidas.
- Comparaciones de cada semilla y el ensamble para todos los puntos, menores al P90 y desde P90/P95/P99.
- Reportes por fecha, píxel (con coordenadas y elevación) y bandas de altitud.
- Atenuación de la rapidez por desacuerdo entre los vectores de las semillas. Este diagnóstico no demuestra por sí solo peor RMSE.

Los percentiles se calculan exclusivamente con las etiquetas del entrenamiento temporal. Las bandas desde P90/P95/P99 están anidadas; no deben sumarse. El error angular se evalúa solo cuando tanto la predicción como la referencia tienen rapidez de al menos 0.5 m/s; se informa su cobertura. Las bandas de altitud son descriptivas, no una clasificación meteorológica.

### Calibración y aceptación

Se prueba `U'=aU, V'=aV` con factores positivos `[0.95, 0.975, 1, 1.025, 1.05, 1.075, 1.10]`. RH y T conservan los valores del baseline con recorte físico. Se elige un único factor usando solamente el **16–20 de junio** y el score local completo, con su referencia climatológica calculada para ese bloque. Se congela ese factor y se comprueba por separado el **21–25** y el **26–30 de junio**, sin volver a ajustarlo. Se respetan las horas ausentes.

Cada bloque posterior debe cumplir simultáneamente:

1. Ganancia de score de al menos `0.0001`.
2. Reducción del RMSE vectorial desde el P90, sin aumentar el RMSE de rapidez de ese grupo.
3. Aumento del RMSE vectorial no intenso de como máximo el 1 %.
4. Al menos 16 instantes, 100 puntos intensos y algún punto no intenso.

Estos umbrales son criterios operativos configurables, no pruebas de significación estadística. Si se elige `a=1` o falla un bloque, la calibración se rechaza y no se exporta candidato. No se busca otro factor mirando las validaciones.

Los resultados se guardan en `resultado_final/completo/experimentos_viento/<identificador>/`. El identificador incorpora código, versiones, configuración y hashes de las entradas. Si la calibración se acepta, se genera **`submission_viento_calibrado.csv`**, con IDs y valores revalidados. **No se sobrescribe `submission.csv`, no se modifican checkpoints y no se realiza ningún envío a Kaggle.**

Los periodos de junio ya fueron consultados durante el desarrollo; no son una prueba ciega. La calibración se comprueba con modelos entrenados antes del 16 de junio y se transfiere a modelos entrenados con todo train: no hay garantía de mejora en test. El score de Kaggle es la comprobación externa disponible.

### Alcance y siguiente paso

Esta etapa implementa diagnóstico y calibración escalar. No añade ponderación de extremos, pérdidas auxiliares ni ajuste de `dec_wind`. Esos experimentos requieren reentrenamiento, otro protocolo/checkpoints y comparación posterior. Antes de repetir `p90_x2`, debe recuperarse la evidencia del experimento descartado.

## Verificación y mantenimiento

```powershell
python -m unittest discover -s tests -v
```

Las pruebas verifican aislamiento temporal, rechazo de calibraciones que fallan después, geometría angular, integridad del baseline, correspondencia de IDs y procedencia de los datos. Las pruebas de integración usan predicciones sintéticas; no representan una nueva medición del modelo real.

`train/wind_analysis.py` es la fuente del cuaderno autónomo. Después de modificarla, regenerar y comprobar:

```powershell
python train/wind_analysis.py --build-notebook
python -m unittest discover -s tests -v
```
