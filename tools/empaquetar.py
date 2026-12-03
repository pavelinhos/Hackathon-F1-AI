"""Empaqueta solo el inventario consolidado; excluye credenciales y archivos ajenos."""
import argparse
import json
import os
import zipfile
from pathlib import Path

from verificar_proyecto import MODES, safe_path, sha256_file, verify

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("dist/Hackaton_reproducible.zip"))
    parser.add_argument("--solo-codigo", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    mode = "codigo" if args.solo_codigo else "completo"
    result = verify(root, mode)
    manifest = json.loads((root / "reproducibilidad.json").read_text(encoding="utf-8"))
    selected = [entry for entry in manifest["files"] if entry["group"] in MODES[mode]]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.zip")
    if output == root / "reproducibilidad.json" or any(
            output == safe_path(root, entry["path"]) for entry in manifest["files"]):
        raise ValueError("El ZIP no puede sobrescribir un archivo del inventario")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for entry in selected:
                archive.write(safe_path(root, entry["path"]), "Hackaton/" + entry["path"])
            archive.write(root / "reproducibilidad.json", "Hackaton/reproducibilidad.json")
        with zipfile.ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"ZIP corrupto: {bad}")
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps(result, ensure_ascii=False))
    print("ZIP:", output)
    print("Archivos:", len(selected) + 1, "| Bytes:", output.stat().st_size)
    print("SHA256:", sha256_file(output))

if __name__ == "__main__":
    main()
