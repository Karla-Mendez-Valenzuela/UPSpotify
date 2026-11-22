"""Prepara y extrae vectores Discogs para la muestra de evaluación de UPSpotify."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import numpy as np

from rasgos_audio import audio_local, leer_metadatos


LIMITE_BYTES = 224 * 1024
HERE = Path(__file__).resolve().parent


def muestra(metadatos, rasgos_previos, max_entrenamiento=0):
    datos = leer_metadatos(metadatos)
    with rasgos_previos.open(encoding='utf-8') as f:
        ids = list(dict.fromkeys(json.loads(line)['id'] for line in f if line.strip()))
    if max_entrenamiento:
        elegidos = set(ids)
        counts = Counter(datos[track]['genero'] for track in ids if datos[track]['particion'] == 'entrenamiento')
        for track, row in datos.items():
            if row['particion'] == 'entrenamiento' and track not in elegidos and counts[row['genero']] < max_entrenamiento:
                ids.append(track)
                counts[row['genero']] += 1
    return [datos[track] for track in ids]


def descarga_fila(fila, carpeta):
    path = carpeta / f"{fila['id']}.mp3"
    if path.is_file():
        return path
    url = fila['url_audio']
    parts = urlsplit(url)
    if (parts.scheme != 'https' or parts.netloc != 'cdn.freesound.org' or parts.query
            or not parts.path.startswith('/mtg-jamendo/raw_30s/audio-low/')):
        raise ValueError('Ruta fuera del archivo de investigación de MTG.')
    last_error = None
    for variant, range_header in ((url, True), (url + '?download=1', True), (url, False)):
        headers = {'User-Agent': 'curl/8.22.0'}
        if range_header:
            headers['Range'] = f'bytes=0-{LIMITE_BYTES - 1}'
        try:
            with urlopen(Request(variant, headers=headers), timeout=6) as response:
                if not response.headers.get('Content-Type', '').split(';')[0] in {'audio/mpeg', 'application/octet-stream'}:
                    raise ValueError('Contenido distinto a audio MP3.')
                data = response.read(LIMITE_BYTES)
            if len(data) < 4096:
                raise ValueError('El fragmento recibido está vacío o es demasiado corto.')
            temp = path.with_suffix('.part')
            temp.write_bytes(data)
            temp.replace(path)
            return path
        except (OSError, ValueError) as error:
            last_error = error
    raise ValueError(str(last_error))


def cachear(args, filas):
    args.cache.mkdir(parents=True, exist_ok=True)

    def task(row):
        try:
            if not audio_local(args.audio_dir, row):
                descarga_fila(row, args.cache)
            return row['particion'], True
        except (ValueError, OSError):
            return row['particion'], False

    results = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(task, filas), 1):
            results[result] += 1
            if i % 200 == 0:
                completed = sum(n for (_, ok), n in results.items() if ok)
                print(f'{completed}/{i} audios disponibles', flush=True)
    print({f'{split}/{"ok" if ok else "no_disponible"}': n for (split, ok), n in results.items()}, flush=True)


def extraer(args, filas):
    from representacion_discogs import N_VECTOR_DISCOGS, VERSION_DISCOGS, vector_discogs
    from threadpoolctl import threadpool_limits

    ready = {}
    if args.reutilizar:
        with np.load(args.reutilizar, allow_pickle=False) as prior:
            if (prior['version'].item() != VERSION_DISCOGS
                    or prior['vectores'].shape != (len(prior['ids']), N_VECTOR_DISCOGS)):
                raise ValueError('Los vectores previos son de otra versión del extractor.')
            ready = dict(zip(prior['ids'].tolist(), prior['vectores']))

    def calcular(row):
        previous = ready.get(row['id'])
        if previous is not None:
            return row, previous, None
        path = audio_local(args.audio_dir, row) or audio_local(args.cache, row)
        if not path:
            return row, None, None
        try:
            vector = np.asarray(vector_discogs(str(path)), dtype=np.float32)
            if vector.shape != (N_VECTOR_DISCOGS,) or not np.isfinite(vector).all():
                raise ValueError('Vector inválido.')
            return row, vector, None
        except (OSError, ValueError, RuntimeError) as error:
            return row, None, error

    ids, vectors, failures = [], [], Counter()
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row, vector, error in pool.map(calcular, filas):
            if vector is None:
                if error and sum(failures.values()) < 8:
                    print(f"{row['id']}: {error}", file=sys.stderr)
                failures[row['particion']] += 1
                continue
            vectors.append(vector)
            ids.append(row['id'])
            if len(ids) % 100 == 0:
                print(f'{len(ids)} audios analizados', flush=True)
    if not vectors:
        raise SystemExit('No se extrajeron vectores de audio.')
    np.savez_compressed(args.salida, ids=ids, vectores=np.stack(vectors), version=np.array(VERSION_DISCOGS))
    print(f'Vectores: {len(ids)}. No analizados: {dict(failures)}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comando', choices=('cachear', 'extraer'))
    parser.add_argument('--metadatos', type=Path, default=HERE / 'metadatos_entrenamiento.csv')
    parser.add_argument('--rasgos-previos', type=Path, default=HERE / 'rasgos_modelo.jsonl')
    parser.add_argument('--audio-dir', type=Path)
    parser.add_argument('--entrenamiento-por-genero', type=int, default=0, metavar='N',
                        help='Conserva la prueba y la validación. Incorpora hasta N pistas de entrenamiento por género.')
    parser.add_argument('--reutilizar', type=Path, help='Archivo NPZ previo con la misma versión de vectores.')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--salida', type=Path, default=HERE / 'vectores_discogs.npz')
    parser.add_argument('--workers', type=int, default=20, choices=range(1, 25), metavar='1-24')
    args = parser.parse_args()
    if args.entrenamiento_por_genero < 0:
        parser.error('--entrenamiento-por-genero debe ser un número no negativo.')
    filas = muestra(args.metadatos, args.rasgos_previos, args.entrenamiento_por_genero)
    (cachear if args.comando == 'cachear' else extraer)(args, filas)


if __name__ == '__main__':
    main()
