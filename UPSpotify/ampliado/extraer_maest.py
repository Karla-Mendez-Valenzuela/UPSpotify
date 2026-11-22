"""Extrae vectores MAEST de la misma colección de audios usada por Discogs-EffNet."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from rasgos_audio import audio_local, leer_metadatos
from representacion_maest import N_VECTOR_MAEST, VERSION_MAEST, vector_maest


HERE = Path(__file__).resolve().parent


def guardar(path, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.npz.part')
    with pending.open('wb') as output:
        np.savez_compressed(output, ids=list(vectors), vectores=np.stack(list(vectors.values())),
                            version=np.array(VERSION_MAEST))
    pending.replace(path)


def leer_previos(path):
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as source:
        ids = source['ids'].tolist()
        features = source['vectores']
        if (source['version'].item() != VERSION_MAEST or features.shape != (len(ids), N_VECTOR_MAEST)
                or len(set(ids)) != len(ids) or not np.isfinite(features).all()):
            raise ValueError('El archivo previo no coincide con esta versión de MAEST.')
        return dict(zip(ids, features))


def extraer(args):
    meta = leer_metadatos(args.metadatos)
    with np.load(args.vectores_base, allow_pickle=False) as source:
        ids = source['ids'].tolist()
    cobertura_train = Counter()
    rows = []
    for track in ids:
        if track not in meta:
            raise ValueError(f'{track} no se encuentra en los metadatos.')
        row = meta[track]
        if row['particion'] == 'entrenamiento':
            if args.entrenamiento and cobertura_train[row['genero']] >= args.entrenamiento:
                continue
            cobertura_train[row['genero']] += 1
        rows.append(row)
    rows.sort(key=lambda row: {'validacion': 0, 'prueba': 1, 'entrenamiento': 2}[row['particion']])
    ready = leer_previos(args.salida)
    pending = [row for row in rows if row['id'] not in ready]
    failed = []

    def representar(row):
        try:
            source = audio_local(args.audio_dir, row) or audio_local(args.cache, row)
            if not source:
                raise ValueError('No hay fragmento local.')
            values = np.asarray(vector_maest(str(source)), dtype=np.float32)
            if values.shape != (N_VECTOR_MAEST,) or not np.isfinite(values).all():
                raise ValueError('MAEST devolvió rasgos no válidos.')
            return row, values, None
        except (ValueError, OSError, RuntimeError) as error:
            return row, None, error

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (row, values, error) in enumerate(pool.map(representar, pending), 1):
            if error is not None:
                failed.append(row)
                if len(failed) <= 12:
                    print(f"{row['id']}: {error}", file=sys.stderr)
            else:
                ready[row['id']] = values
            if i % 100 == 0 and ready:
                guardar(args.salida, ready)
                print(f'MAEST: {i}/{len(pending)} nuevos fragmentos procesados.', flush=True)
    if ready:
        guardar(args.salida, ready)
    print(f'MAEST: {len(ready)} vectores. Fallos: {dict(Counter(row["particion"] for row in failed))}.', flush=True)
    if any(row['particion'] != 'entrenamiento' for row in failed):
        raise SystemExit('No se pudo mantener completa la muestra de validación o prueba.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadatos', type=Path, default=HERE / 'metadatos_entrenamiento.csv')
    parser.add_argument('--vectores-base', type=Path, default=HERE / 'vectores_discogs.npz')
    parser.add_argument('--audio-dir', type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--salida', type=Path, default=HERE / 'vectores_maest.npz')
    parser.add_argument('--entrenamiento', type=int, default=0,
                        help='Máximo por género en entrenamiento. Cero usa toda la muestra disponible.')
    parser.add_argument('--workers', type=int, default=8, choices=range(1, 17), metavar='1-16')
    args = parser.parse_args()
    if args.entrenamiento < 0:
        parser.error('--entrenamiento debe ser no negativo.')
    extraer(args)


if __name__ == '__main__':
    main()
