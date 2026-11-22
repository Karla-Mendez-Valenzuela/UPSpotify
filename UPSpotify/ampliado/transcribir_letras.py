"""Enriquece un CSV con transcripciones de grabaciones locales autorizadas."""

import argparse
import csv
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile


ORIGEN = "Transcripción automática (faster-whisper). Requiere revisión."
EXTENSIONES = (".mp3", ".low.mp3", ".wav")
CATEGORIAS_CC = ("by", "by-sa", "by-nc", "by-nc-sa", "by-nd", "by-nc-nd", "cc0")


def argumentos():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Usa únicamente archivos locales para los que tengas autorización de "
            "transcribir y utilizar la letra. Prepara un modelo CTranslate2 de "
            "faster-whisper e instala faster-whisper por separado. El programa funciona "
            "sin consultar servicios externos. El acompañamiento y la pronunciación "
            "cantada pueden producir errores u omisiones. Revisa las transcripciones "
            "antes de mostrarlas. Las letras existentes se conservan."
        ),
    )
    parser.add_argument("catalogo", type=Path, help="CSV de entrada en UTF-8, con id o track_id")
    parser.add_argument("audio", type=Path, help="carpeta con {id}.mp3, {id}.low.mp3 o {id}.wav")
    parser.add_argument("salida", type=Path, help="CSV de salida distinto del catálogo original")
    parser.add_argument("--modelo", type=Path, required=True, help="ruta local del modelo CTranslate2")
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--idioma", help="código de idioma, p. ej. es; por defecto se detecta")
    parser.add_argument(
        "--licencia-audio", action="append", choices=CATEGORIAS_CC,
        help="filtra por la licencia declarada del audio; puede repetirse",
    )
    parser.add_argument("--limite", type=int, help="máximo de audios nuevos a procesar en esta ejecución")
    opciones = parser.parse_args()
    if opciones.limite is not None and opciones.limite < 1:
        parser.error("--limite debe ser positivo")
    for campo in ("catalogo", "audio", "salida", "modelo"):
        setattr(opciones, campo, getattr(opciones, campo).resolve())
    if opciones.salida == opciones.catalogo:
        parser.error("el CSV de salida debe estar en una ruta distinta")
    if not opciones.catalogo.is_file():
        parser.error("no se encontró el CSV de entrada")
    if not opciones.audio.is_dir():
        parser.error("no se encontró la carpeta de audio local")
    faltantes = [
        archivo for archivo in ("model.bin", "config.json", "tokenizer.json")
        if not (opciones.modelo / archivo).is_file()
    ]
    if faltantes:
        parser.error("--modelo debe apuntar a un modelo CTranslate2 local completo. Faltan: " + ", ".join(faltantes))
    return opciones


def leer_catalogo(ruta):
    # Las letras de múltiples párrafos se leen como un solo campo CSV.
    csv.field_size_limit(2**24)
    with ruta.open(encoding="utf-8-sig", newline="") as archivo:
        lector = csv.DictReader(archivo)
        columnas = lector.fieldnames or []
        campo_id = "id" if "id" in columnas else "track_id"
        if campo_id not in columnas or len(set(columnas)) != len(columnas):
            raise ValueError("el catálogo necesita encabezados únicos y una columna id o track_id")
        filas = list(lector)
    identificadores = set()
    for fila in filas:
        if None in fila or any(valor is None for valor in fila.values()):
            raise ValueError("el catálogo tiene filas de longitud diferente al encabezado")
        identificador = fila[campo_id].strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", identificador):
            raise ValueError(f"identificador vacío o inválido: {identificador!r}")
        if identificador in identificadores:
            raise ValueError(f"identificador duplicado: {identificador}")
        identificadores.add(identificador)
    columnas += [campo for campo in ("letra", "fuente_letra") if campo not in columnas]
    return filas, columnas, campo_id


def licencia_cc(texto):
    texto = texto.strip().lower()
    if "creativecommons.org/publicdomain/zero/" in texto:
        return "cc0"
    licencia = re.search(r"creativecommons\.org/licenses/([a-z-]+)/", texto)
    return licencia[1] if licencia else texto


def instrumental_explicito(fila):
    if any(fila.get(campo, "").strip().casefold() == "instrumental" for campo in
           ("tipo_audio", "vocalinstrumental", "tipo_pista", "genero")):
        return True
    return any(fila.get(campo, "").strip().casefold() in {"true", "sí", "si", "yes", "1"}
               for campo in ("es_instrumental", "instrumental"))


def transcribir(modelo, ruta, idioma):
    segmentos, info = modelo.transcribe(
        str(ruta),
        language=idioma,
        vad_filter=True,
        condition_on_previous_text=False,
        beam_size=5,
    )
    if idioma is None and info.language_probability < 0.60:
        return ""
    lineas = []
    for segmento in segmentos:
        if segmento.no_speech_prob > 0.60 or segmento.avg_logprob < -1.0:
            continue
        linea = " ".join(segmento.text.split())
        if linea:
            lineas.append(linea)
    letra = "\n".join(lineas)
    palabras = re.findall(r"[^\W\d_]+", letra.casefold())
    return letra if len(palabras) >= 12 and len(set(palabras)) >= 4 else ""


def huella(audio, opciones, fila):
    estado = audio.stat()
    version = (opciones.modelo / "model.bin").stat()
    return json.dumps((
        str(audio.resolve()), estado.st_size, estado.st_mtime_ns,
        str(opciones.modelo), version.st_size, version.st_mtime_ns,
        opciones.idioma, opciones.dispositivo,
        fila.get("titulo", ""), fila.get("artista", ""),
    ), ensure_ascii=False)


def guardar_csv(ruta, columnas, filas):
    temporal = None
    try:
        with NamedTemporaryFile(
            "w", newline="", encoding="utf-8-sig", delete=False, dir=ruta.parent,
            prefix=ruta.name + ".", suffix=".tmp",
        ) as archivo:
            temporal = Path(archivo.name)
            escritor = csv.DictWriter(archivo, fieldnames=columnas)
            escritor.writeheader()
            escritor.writerows(filas)
            archivo.flush()
            os.fsync(archivo.fileno())
        os.replace(temporal, ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


def enriquecer(opciones, conexion, filas, campo_id, resumen):
    modelo = None
    for fila in filas:
        identificador = fila[campo_id].strip()
        if fila.get("letra", "").strip():
            resumen["letras conservadas"] += 1
            continue
        if instrumental_explicito(fila):
            resumen["instrumentales declaradas"] += 1
            continue
        if opciones.licencia_audio and licencia_cc(fila.get("licencia_audio", "")) not in opciones.licencia_audio:
            resumen["fuera del filtro de licencia"] += 1
            continue
        candidatas = (opciones.audio / (identificador + ext) for ext in EXTENSIONES)
        ruta = next((audio for audio in candidatas if audio.is_file()), None)
        if ruta is None:
            resumen["sin archivo local"] += 1
            continue
        firma = huella(ruta, opciones, fila)
        guardada = conexion.execute(
            "SELECT letra FROM progreso WHERE id = ? AND firma = ?", (identificador, firma),
        ).fetchone()
        if guardada is not None:
            letra = guardada[0]
            resumen["reutilizadas del progreso"] += 1
        else:
            if opciones.limite is not None and resumen["audios nuevos"] >= opciones.limite:
                resumen["pendientes por límite"] += 1
                continue
            if modelo is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as error:
                    raise RuntimeError("instala faster-whisper con: python -m pip install faster-whisper") from error
                modelo = WhisperModel(
                    str(opciones.modelo),
                    device=opciones.dispositivo,
                    compute_type="int8" if opciones.dispositivo == "cpu" else "float16",
                    local_files_only=True,
                )
            resumen["audios nuevos"] += 1
            try:
                letra = transcribir(modelo, ruta, opciones.idioma)
            except Exception as error:
                resumen["errores de audio"] += 1
                print(f"{identificador}: {error}", file=sys.stderr)
                continue
            with conexion:
                conexion.execute(
                    "INSERT OR REPLACE INTO progreso (id, firma, letra) VALUES (?, ?, ?)",
                    (identificador, firma, letra),
                )
        if letra:
            fila["letra"] = letra
            fila["fuente_letra"] = ORIGEN
            resumen["transcripciones añadidas"] += 1
        else:
            resumen["sin texto con confianza suficiente"] += 1


def main():
    opciones = argumentos()
    progreso = opciones.salida.with_suffix(opciones.salida.suffix + ".progreso.sqlite3").resolve()
    if progreso in {opciones.catalogo, opciones.salida}:
        print("La ruta de progreso coincide con una ruta del catálogo.", file=sys.stderr)
        return 1
    try:
        filas, columnas, campo_id = leer_catalogo(opciones.catalogo)
        opciones.salida.parent.mkdir(parents=True, exist_ok=True)
        resumen = dict.fromkeys((
            "letras conservadas", "instrumentales declaradas", "fuera del filtro de licencia",
            "sin archivo local", "reutilizadas del progreso", "pendientes por límite",
            "audios nuevos", "errores de audio", "transcripciones añadidas",
            "sin texto con confianza suficiente",
        ), 0)
        interrumpida = False
        with closing(sqlite3.connect(progreso)) as conexion:
            conexion.execute(
                "CREATE TABLE IF NOT EXISTS progreso "
                "(id TEXT PRIMARY KEY, firma TEXT NOT NULL, letra TEXT NOT NULL)"
            )
            try:
                enriquecer(opciones, conexion, filas, campo_id, resumen)
            except KeyboardInterrupt:
                interrumpida = True
        guardar_csv(opciones.salida, columnas, filas)
    except (OSError, ValueError, RuntimeError, sqlite3.Error, csv.Error) as error:
        print(f"No se completó la exportación: {error}", file=sys.stderr)
        return 1
    print(f"CSV: {opciones.salida}")
    print(f"Progreso para reanudar: {progreso}")
    for etiqueta, cantidad in resumen.items():
        print(f"{etiqueta}: {cantidad}")
    if interrumpida:
        return 130
    return 1 if resumen["errores de audio"] else 0


if __name__ == "__main__":
    sys.exit(main())
