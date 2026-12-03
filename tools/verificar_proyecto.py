"""Valida codigo, datos y artefactos sin NumPy/PyTorch. No entrena modelos."""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import re
import struct
import zipfile
from pathlib import Path

MODES = {
    "codigo": {"codigo"},
    "datos": {"codigo", "datos"},
    "completo": {"codigo", "datos", "evidencia", "pesos_seleccion", "referencia"},
}

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def safe_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Ruta fuera del proyecto: {relative}")
    return path

def npy_header(stream):
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("Cabecera NPY invalida")
    version = tuple(stream.read(2))
    if version[0] not in (1, 2, 3):
        raise ValueError(f"Version NPY no soportada: {version}")
    size_bytes = 2 if version[0] == 1 else 4
    raw = stream.read(size_bytes)
    length = struct.unpack("<H" if size_bytes == 2 else "<I", raw)[0]
    encoding = "utf-8" if version[0] == 3 else "latin1"
    return ast.literal_eval(stream.read(length).decode(encoding).strip())

def read_text_array(archive, member):
    with archive.open(member) as stream:
        header = npy_header(stream)
        if not header["descr"].startswith("<U") or header["fortran_order"]:
            raise ValueError(f"Array de texto incompatible: {member}")
        width = int(header["descr"][2:]) * 4
        raw = stream.read()
        count = math.prod(header["shape"])
        if len(raw) != count * width:
            raise ValueError(f"Longitud incompatible: {member}")
        return [raw[start:start+width].decode("utf-32-le").rstrip("\0")
                for start in range(0, len(raw), width)]

def verify_data(root):
    layouts = {
        "train.npz": {"X.npy": (2935,17,13,4), "Y.npy": (2935,70,35,4), "times.npy": (2935,)},
        "test.npz": {"X.npy": (792,17,13,4), "times.npy": (792,)},
        "static.npz": {"dem.npy": (70,35), "gfs_lats.npy": (17,), "gfs_lons.npy": (13,),
                       "wrf_lats.npy": (70,), "wrf_lons.npy": (35,), "vars.npy": (4,)},
    }
    times = {}
    for name, expected in layouts.items():
        with zipfile.ZipFile(root / "data" / name) as archive:
            for member, shape in expected.items():
                with archive.open(member) as stream:
                    header = npy_header(stream)
                if tuple(header["shape"]) != shape or header["fortran_order"]:
                    raise ValueError(f"Forma/orden incompatible: {name}/{member}")
                expected_dtype = "<U10" if member == "times.npy" else "<U2" if member == "vars.npy" else "<f4"
                if header["descr"] != expected_dtype:
                    raise ValueError(f"Tipo incompatible: {name}/{member}")
            if name != "static.npz":
                times[name] = read_text_array(archive, "times.npy")
            elif read_text_array(archive, "vars.npy") != ["RH","T","U","V"]:
                raise ValueError("Orden de variables incorrecto")
    train, test = times["train.npz"], times["test.npz"]
    if len(set(train)) != len(train) or len(set(test)) != len(test) or set(train) & set(test):
        raise ValueError("Fechas duplicadas o compartidas entre train/test")
    counts = {
        "train_seleccion": sum(t < "2024060100" for t in train),
        "evaluacion_seleccion": sum("2024060100" <= t < "2024061600" and int(t[-2:]) % 3 == 0 for t in train),
        "train_temporal": sum(t < "2024061600" for t in train),
        "evaluacion_temporal": sum(t >= "2024061600" and int(t[-2:]) % 3 == 0 for t in train),
    }
    if counts != {"train_seleccion":2239,"evaluacion_seleccion":120,
                  "train_temporal":2599,"evaluacion_temporal":112}:
        raise ValueError(f"Particiones incompatibles: {counts}")
    expected_times = {t for t in test if int(t[-2:]) % 3 == 0}
    coverage = {stamp: 0 for stamp in expected_times}
    rows = 0
    with (root / "data/sample_submission.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["id","RH","T","U","V"]:
            raise ValueError("Columnas de plantilla incompatibles")
        for row in reader:
            value = row["id"]
            if not re.fullmatch(r"[0-9]{10}_[0-9]{2}_[0-9]{2}", value):
                raise ValueError(f"ID invalido: {value}")
            stamp, r, c = value.split("_")
            r, c = int(r), int(c)
            if stamp not in coverage or not (0 <= r < 70 and 0 <= c < 35):
                raise ValueError(f"ID fuera de test/grilla: {value}")
            bit = 1 << (r * 35 + c)
            if coverage[stamp] & bit:
                raise ValueError(f"ID duplicado: {value}")
            coverage[stamp] |= bit
            rows += 1
    if len(coverage) != 264 or rows != 646800 or any(mask.bit_count() != 2450 for mask in coverage.values()):
        raise ValueError("La plantilla no cubre completamente los 264 instantes y la grilla")
    return {**counts, "instantes_test_puntuados":len(coverage), "filas_submission":rows}

def verify_submission(root):
    record = json.loads((root / "results/registro_submission.json").read_text(encoding="utf-8"))
    submission_path = safe_path(root, record["path"])
    with (root / "data/sample_submission.csv").open(newline="", encoding="utf-8") as a, \
         submission_path.open(newline="", encoding="utf-8") as b:
        template, submission = csv.DictReader(a), csv.DictReader(b)
        if submission.fieldnames != template.fieldnames:
            raise ValueError("Columnas del CSV local incompatibles")
        count = 0
        for expected, actual in itertools.zip_longest(template, submission):
            if expected is None or actual is None or actual["id"] != expected["id"]:
                raise ValueError(f"Cantidad u orden de IDs incompatible, fila {count+1}")
            if not all(math.isfinite(float(actual[var])) for var in ("RH","T","U","V")):
                raise ValueError(f"Valor no finito, fila {count+1}")
            count += 1
    return count

def verify(root, mode="datos"):
    root = Path(root).resolve()
    manifest = json.loads((root / "reproducibilidad.json").read_text(encoding="utf-8"))
    checked = 0
    for entry in manifest["files"]:
        if entry["group"] not in MODES[mode]:
            continue
        path = safe_path(root, entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"Falta {entry['path']}; revisa README y el modo elegido")
        if path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Archivo modificado/corrupto: {entry['path']}")
        checked += 1
    notebook = json.loads((root / "train/submission_notebook.ipynb").read_text(encoding="utf-8"))
    if notebook["nbformat"] != 4:
        raise ValueError("Formato de notebook incorrecto")
    code_cells = 0
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{index}", "exec")
            code_cells += 1
    for path in list((root / "tools").glob("*.py")) + list((root / "app").glob("*.py")):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    result = {"modo":mode, "archivos_sha256_ok":checked, "celdas_python_compilan":code_cells}
    if mode in ("datos","completo"):
        result.update(verify_data(root))
    if mode == "completo":
        result["filas_csv_local_verificadas"] = verify_submission(root)
    result["entrenamiento_ejecutado"] = False
    result["score_kaggle_verificado"] = False
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--modo", choices=MODES, default="datos")
    args = parser.parse_args()
    try:
        result = verify(args.root, args.modo)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        parser.exit(1, f"ERROR: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("El entrenamiento, la inferencia numerica y el score de Kaggle no se verifican con este comando.")

if __name__ == "__main__":
    main()
