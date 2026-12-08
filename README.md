# Hackathon F1 AI — downscaling GFS a WRF

## Decisión vigente: conservar el baseline

La calibración escalar de viento queda **descartada** por decisión del usuario tras la ejecución revisada en el commit `00ec198a584c13e5a636df21966e6c7f18a6caab`. No se incorpora el factor `0.975` a la entrega.

La entrega de referencia es el `submission.csv` producido por `submission_notebook.ipynb`, con recorte de humedad a `[0, 100]` y viento U/V del ensamble original:

- Score temporal: **0.349301596620174**; no es score de Kaggle.
- SHA256 registrado para el CSV: `bebf27b273627c24956f856e162d005e4c1f8ffba077205328f63162da1104a0`.
- Archivo generado en Colab: `/content/drive/MyDrive/hackaton/completo/submission.csv`.

El factor experimental mejoró el score del 21–25 de junio, pero empeoró el viento intenso; del 26–30 de junio empeoró tanto el score como el viento intenso. Ambos bloques rechazaron el candidato. Los notebooks, checkpoints y salidas de referencia se conservan; el experimento permanece como antecedente y no define la entrega vigente.

## Modelo de referencia

[train/submission_notebook.ipynb](train/submission_notebook.ipynb) contiene la ejecución de referencia: CNN con ramas RH/T y U/V, tres semillas y recorte de RH a `[0, 100]` después del ensamble. Sus resultados guardados se conservan.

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
