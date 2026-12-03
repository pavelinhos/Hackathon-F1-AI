# Modelos por etapa

**No están disponibles los tres checkpoints definitivos de la entrega.** Recuperarlos de la sesión original o regenerarlos con train/submission_notebook.ipynb.

En el paquete local se conservan seleccion/checkpoint_split_wind_seed{0,1,2}.pt, extraídos sin modificar del experimento; épocas 23/21/22, entrenamiento anterior al 1 junio. Incluyen normalización de selección y no sustituyen a los modelos finales. Su formato histórico no tiene la firma exigida para reutilizar checkpoints nuevos.

Una nueva ejecución guarda los finales en resultado_final/completo/modelos/submission_seed{0,1,2}.pt, con normalización y metadatos, sin optimizador. Binarios excluidos de Git; hashes en reproducibilidad.json.
