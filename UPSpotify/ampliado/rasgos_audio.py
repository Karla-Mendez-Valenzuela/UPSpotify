"""Extrae rasgos de audio para clasificar géneros sin usar las letras ni el título."""

import argparse
import csv
import io
import json
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import soundfile as sf
from scipy import fft, signal
from threadpoolctl import threadpool_limits


VERSION_RASGOS = "mfcc-croma-espectro-8s-v1"
FRECUENCIA = 16000
SEGUNDOS = 8
FFT = 512
SALTO = 256
MAX_BYTES = 224 * 1024
PARTICIONES = ("entrenamiento", "validacion", "prueba")
CAMPOS = ("id", "genero", "artista_id", "particion", "url_audio")
N_RASGOS = 108


@lru_cache(maxsize=1)
def bancos():
    frecuencias = fft.rfftfreq(FFT, 1 / FRECUENCIA).astype(np.float32)
    max_mel = 2595 * np.log10(1 + (FRECUENCIA / 2) / 700)
    puntos = 700 * np.expm1(np.linspace(0, max_mel, 42) * np.log(10) / 2595)
    inferior = ((frecuencias - puntos[:-2, None]) / np.diff(puntos)[:-1, None])
    superior = ((puntos[2:, None] - frecuencias) / np.diff(puntos)[1:, None])
    banco_mel = np.maximum(0, np.minimum(inferior, superior)).astype(np.float32)

    banco_croma = np.zeros((12, len(frecuencias)), dtype=np.float32)
    validas = np.flatnonzero((frecuencias >= 60) & (frecuencias <= 5000))
    notas = 69 + 12 * np.log2(frecuencias[validas] / 440)
    midi = np.floor(notas).astype(int)
    fraccion = notas - midi
    banco_croma[midi % 12, validas] = 1 - fraccion
    banco_croma[(midi + 1) % 12, validas] = fraccion
    return frecuencias, banco_mel, banco_croma, np.hanning(FFT).astype(np.float32)


def extraer_rasgos(archivo):
    """Acepta ruta o flujo binario de audio y devuelve un vector de np.float32."""
    with sf.SoundFile(archivo) as sonido:
        frecuencia_origen = sonido.samplerate
        onda = sonido.read(SEGUNDOS * frecuencia_origen, dtype="float32", always_2d=True).mean(axis=1)
    if len(onda) < 2 * frecuencia_origen or not np.isfinite(onda).all() or np.max(np.abs(onda)) < 1e-5:
        raise ValueError("Se requieren al menos dos segundos de audio válido y audible.")
    if frecuencia_origen != FRECUENCIA:
        onda = signal.resample_poly(onda, FRECUENCIA, frecuencia_origen)

    frecuencias, banco_mel, banco_croma, ventana = bancos()
    tramas = np.lib.stride_tricks.sliding_window_view(onda, FFT)[::SALTO]
    magnitud = np.abs(fft.rfft(tramas * ventana, axis=1, workers=1))
    potencia = np.square(magnitud)
    eps = np.float32(1e-8)
    mfcc = fft.dct(np.log(potencia @ banco_mel.T + eps), type=2, norm="ortho", axis=1)[:, :18]
    cambio_mfcc = np.diff(mfcc[:, :8], axis=0, prepend=mfcc[:1, :8])
    croma = potencia @ banco_croma.T
    croma /= np.maximum(croma.sum(axis=1, keepdims=True), eps)

    total = np.maximum(magnitud.sum(axis=1), eps)
    normalizada = magnitud / total[:, None]
    centroide = normalizada @ frecuencias
    ancho = np.sqrt(np.sum(normalizada * (frecuencias - centroide[:, None]) ** 2, axis=1))
    rolloff = frecuencias[(np.cumsum(magnitud, axis=1) >= total[:, None] * .85).argmax(axis=1)]
    flujo = np.sum(np.maximum(np.diff(normalizada, axis=0, prepend=normalizada[:1]), 0), axis=1)
    cruces = np.mean(np.signbit(tramas[:, :-1]) != np.signbit(tramas[:, 1:]), axis=1)
    rms = np.sqrt(np.mean(tramas ** 2, axis=1))
    planitud = np.exp(np.mean(np.log(potencia + eps), axis=1)) / (np.mean(potencia, axis=1) + eps)
    log_baja = np.log(np.sum(potencia[:, frecuencias < 250], axis=1) + eps)
    log_alta = np.log(np.sum(potencia[:, frecuencias >= 3000], axis=1) + eps)
    medidas = np.column_stack((mfcc, cambio_mfcc, croma, centroide, ancho, rolloff, flujo, cruces, rms, planitud, log_baja, log_alta))

    mod = np.abs(fft.rfft((flujo - flujo.mean()) * np.hanning(len(flujo)))) ** 2
    bpm = fft.rfftfreq(len(flujo), SALTO / FRECUENCIA) * 60
    limites = (40, 60, 80, 100, 120, 150, 180, 220, 260, 320, 420)
    bandas_ritmo = [mod[(bpm >= a) & (bpm < b)].sum() for a, b in zip(limites, limites[1:])]
    bandas_ritmo = np.asarray(bandas_ritmo) / max(sum(bandas_ritmo), eps)
    rango_rms = np.quantile(rms, .9) - np.quantile(rms, .1)
    rango_centroide = np.quantile(centroide, .9) - np.quantile(centroide, .1)
    return np.concatenate((medidas.mean(axis=0), medidas.std(axis=0), bandas_ritmo, [rango_rms, rango_centroide, np.max(rms), np.mean(rms < .01)])).astype(np.float32)


def audio_remoto(url, timeout):
    partes = urlsplit(url)
    if partes.scheme != "https" or partes.netloc != "cdn.freesound.org" or not partes.path.startswith("/mtg-jamendo/raw_30s/audio-low/") or partes.query:
        raise ValueError("URL fuera del archivo público MTG-Jamendo de FreeSound.")
    ultimo_error = None
    for variante in (url, f"{url}?download=1"):
        solicitud = urllib.request.Request(variante, headers={"Range": f"bytes=0-{MAX_BYTES - 1}", "User-Agent": "UPSpotify-academic/1.0"})
        try:
            with urllib.request.urlopen(solicitud, timeout=timeout) as respuesta:
                return extraer_rasgos(io.BytesIO(respuesta.read(MAX_BYTES)))
        except (ValueError, OSError, RuntimeError) as error:
            ultimo_error = error
    raise ValueError(f"No se pudo leer un fragmento de audio: {ultimo_error}") from ultimo_error


def audio_local(raiz, fila):
    if raiz is None:
        return None
    pista = fila["id"]
    carpeta = pista[-2:].zfill(2)
    for directorio in (raiz, raiz / carpeta):
        for extension in (".mp3", ".low.mp3", ".wav"):
            archivo = directorio / f"{pista}{extension}"
            if archivo.is_file():
                return archivo
    return None


def leer_metadatos(archivo):
    datos = {}
    with archivo.open(encoding="utf-8-sig", newline="") as entrada:
        lector = csv.DictReader(entrada)
        if not set(CAMPOS).issubset(lector.fieldnames or ()):
            raise ValueError(f"Columnas requeridas: {', '.join(CAMPOS)}.")
        for fila in lector:
            pista = fila["id"]
            if not pista.isascii() or not pista.isdecimal() or pista in datos or fila["particion"] not in PARTICIONES or not fila["genero"] or not fila["artista_id"]:
                raise ValueError(f"Metadatos inválidos o duplicados en la línea {lector.line_num}.")
            datos[pista] = fila
    return datos


def leer_rasgos_existentes(archivo, datos):
    hechos = set()
    if not archivo.exists():
        return hechos
    with archivo.open(encoding="utf-8") as entrada:
        for linea, texto in enumerate(entrada, start=1):
            fila = json.loads(texto)
            pista = fila["id"]
            if pista in hechos or pista not in datos or fila.get("version") != VERSION_RASGOS or len(fila.get("rasgos", ())) != N_RASGOS or any(fila.get(campo) != datos[pista][campo] for campo in CAMPOS[1:-1]):
                raise ValueError(f"La línea {linea} de {archivo} no coincide con esta versión o selección de datos.")
            hechos.add(pista)
    return hechos


def ejecutar(args):
    datos = leer_metadatos(args.metadatos)
    hechos = leer_rasgos_existentes(args.salida, datos)
    completados = Counter((datos[pista]["genero"], datos[pista]["particion"]) for pista in hechos)
    grupos = defaultdict(deque)
    for pista, fila in datos.items():
        if pista not in hechos:
            grupos[(fila["genero"], fila["particion"])].append(fila)
    limites = {particion: getattr(args, particion) for particion in PARTICIONES}

    def procesar(fila):
        try:
            local = audio_local(args.audio_dir, fila)
            if local is not None:
                vector = extraer_rasgos(local)
            elif args.remoto:
                vector = audio_remoto(fila["url_audio"], args.timeout)
            else:
                raise ValueError("No se encontró audio local.")
            if vector.size != N_RASGOS or not np.isfinite(vector).all():
                raise ValueError("El extractor devolvió rasgos inválidos.")
            return {**{campo: fila[campo] for campo in CAMPOS[:-1]}, "version": VERSION_RASGOS, "rasgos": [float(f"{x:.7g}") for x in vector]}, None
        except (OSError, ValueError, RuntimeError) as error:
            return None, error

    nuevos = descartados = 0
    fallos_muestra = []
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("a", encoding="utf-8", buffering=1) as salida, threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            lote = [(clave, candidatos.popleft()) for clave, candidatos in grupos.items()
                    if candidatos and (limites[clave[1]] is None or completados[clave] < limites[clave[1]])]
            if not lote:
                break
            for (clave, candidato), (resultado, error) in zip(lote, pool.map(procesar, (row for _, row in lote))):
                    if error is not None:
                        descartados += 1
                        if len(fallos_muestra) < 10:
                            fallos_muestra.append(f"{candidato['id']}: {error}")
                        continue
                    salida.write(json.dumps(resultado, ensure_ascii=False, separators=(",", ":")) + "\n")
                    completados[clave] += 1
                    nuevos += 1
                    if nuevos % 100 == 0:
                        print(f"Extraídos {nuevos}; descartados {descartados}.", file=sys.stderr, flush=True)

    cuotas = {f"{genero}/{particion}": completados[(genero, particion)] for genero, particion in sorted({(fila['genero'], fila['particion']) for fila in datos.values()})}
    print(json.dumps({"version": VERSION_RASGOS, "dimension": N_RASGOS, "previos": len(hechos), "nuevos": nuevos, "descartados": descartados, "muestra_fallos": fallos_muestra, "por_grupo": cuotas}, ensure_ascii=False, indent=2))
    return 0 if nuevos or hechos else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comandos = parser.add_subparsers(dest="comando", required=True)
    cmd = comandos.add_parser("extraer", help="Extraer un vector por pista y guardarlo en JSONL.")
    cmd.add_argument("--metadatos", type=Path, required=True)
    cmd.add_argument("--salida", type=Path, required=True)
    cmd.add_argument("--audio-dir", type=Path, help="Carpeta opcional de pistas MP3 o WAV locales.")
    cmd.add_argument("--remoto", action="store_true", help="Usar la fuente académica para pistas sin audio local.")
    cmd.add_argument("--workers", type=int, default=8)
    cmd.add_argument("--timeout", type=float, default=12, help="Espera máxima en segundos por conexión remota.")
    for particion in PARTICIONES:
        cmd.add_argument(f"--{particion}", type=int, help="Máximo de pistas por género en esta partición.")
    args = parser.parse_args()
    if (args.audio_dir is None and not args.remoto) or not 1 <= args.workers <= 24 or args.timeout <= 0 or any(getattr(args, p) is not None and getattr(args, p) < 0 for p in PARTICIONES):
        parser.error("Indica --audio-dir o --remoto y emplea límites no negativos, de 1 a 24 workers y timeout positivo.")
    if args.audio_dir is not None and not args.audio_dir.is_dir():
        parser.error(f"No existe la carpeta de audio {args.audio_dir}.")
    try:
        return ejecutar(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
