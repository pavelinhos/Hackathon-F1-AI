# Reporte del proyecto · F1-AI

Estado: modelado consolidado; definición e integración del producto pendientes.

## 1. Modelo

Ensamble de tres CNN con historia de tres horas, relieve y decoder separado RH/T y U/V, 143596 parámetros cada una. MSE de anomalías normalizadas. Semillas 0/1/2, épocas 23/21/22 y pesos 1/3.

Selección 1–15 junio cada tres horas: 0.3873901443. Kaggle reportado por captura: 0.46409. Son periodos distintos. No hay un manifiesto final que vincule el CSV local a la captura, ni checkpoints disponibles del entrenamiento con todo train.

## 2. Usuario y problema

Pendiente de definición con el equipo. El ejemplo original ilustra heladas, pero no se ha confirmado como producto elegido.

## 3. Propuesta de valor

Pendiente. No se atribuyen beneficios económicos o reducción de riesgo no medidos.

## 4. Diferenciación

Pendiente de validar con usuarios. Un mejor score no demuestra por sí solo diferenciación de producto.

## 5. Uso de predicciones

Flujo GFS → mapas RH/T/U/V consolidado. App conserva un modelo de interpolación de relleno; falta cargar los tres modelos finales y su normalización.

## 6. Limitaciones

Subestimación de rapidez intensa, evaluación ya consultada y trazabilidad final incompleta. Recuperar/regenerar pesos finales, validar otro periodo e integrar el producto.

Integrantes, enlaces de producto/video y tiempo de inferencia: pendientes. No se inventan datos para completar el reporte.
