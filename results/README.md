# Resultados conservados

- ../data/submission.csv: CSV local sin reescribir, conservado en su ubicacion original.
- registro_submission.json: SHA256, tamaño, filas y límites de vinculación con el score reportado.
- seleccion/: tablas pequeñas y manifiesto del experimento de decoder; no son resultados del entrenamiento con todo train.

Se retiraron predicciones NPZ intermedias tras conservar tablas y tres checkpoints. Notebooks ejecutados recuperables en el commit previo de docs/LIMPIEZA.json. El verificador no calcula score de test; 0.46409 procede de la captura del usuario.
