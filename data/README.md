# Datos oficiales y CSV conservado

Entradas: train.npz, test.npz, static.npz y sample_submission.csv. Tambien se conserva submission.csv en su ubicacion original porque estaba en uso; no es un dato de entrenamiento. No hay otra copia activa.

Binarios excluidos de Git y disponibles en el paquete completo. Las cuatro entradas pueden obtenerse de la competencia hackathon-ia-pucp-2026 de Kaggle. Verificar: `python tools/verificar_proyecto.py --modo datos`. Hashes en reproducibilidad.json; procedencia del CSV en results/registro_submission.json. No usar Open-Meteo para entrenar o entregar.
