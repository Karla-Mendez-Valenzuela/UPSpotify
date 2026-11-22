"""Construye un catálogo balanceado a partir de los archivos oficiales de MTG y MulJam."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow


GENEROS = {
    'Alternativa': {'alternative'},
    'Cantautor': {'singersongwriter'},
    'Blues': {'blues', 'bluesrock'},
    'Country': {'country'},
    'Dance': {'dance'},
    'Electrónica': {'electronic'},
    'Experimental': {'experimental'},
    'Folk': {'folk'},
    'Funk': {'funk'},
    'Hip-hop': {'hiphop'},
    'Indie': {'indie'},
    'Jazz': {'jazz'},
    'Latina': {'latin'},
    'Metal': {'metal', 'heavymetal', 'thrashmetal', 'deathmetal', 'blackmetal', 'powermetal'},
    'Pop': {'pop'},
    'Punk': {'punk'},
    'R&B': {'rnb'},
    'Reggae': {'reggae', 'rootsreggae'},
    'Rock': {'rock'},
    'World music': {'world', 'worldmusic', 'worldfusion'},
}
MINIMOS = {'entrenamiento': 60, 'validacion': 12, 'prueba': 12}
CATALOGO = ['id', 'titulo', 'artista', 'genero', 'letra', 'fuente_letra',
            'url_reproducir', 'url_jamendo', 'licencia_audio']
MODELO = ['id', 'genero', 'artista_id', 'particion', 'url_audio', 'sha256_audio',
          'etiquetas_originales']
MULJAM = '0b66527ed2f7ade13944b43364de403f8d99e638'
LETRAS = f'https://github.com/zhuole1025/LyricWhiz/blob/{MULJAM}/MulJam/train'
ARCHIVO = 'https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low/'


def tsv(path):
    with path.open(encoding='utf-8', newline='') as source:
        reader = csv.reader(source, delimiter='\t', quoting=csv.QUOTE_NONE)
        next(reader)
        return {row[0]: row for row in reader if row and row[0].startswith('track_')}


def letras_con_fuente(path):
    word = re.compile(r'[^\W\d_]+')
    with ZipFile(path) as source:
        for member in source.namelist():
            if match := re.search(r'/MulJam/train/(\d+)\.json$', member):
                text = ' '.join(json.loads(source.read(member))['output'].split())
                tokens = word.findall(text.casefold())
                if len(tokens) >= 25 and len(set(tokens)) >= 12:
                    yield int(match[1]), text


def licencias(path):
    for block in path.read_text(encoding='utf-8').split('\n\n'):
        lines = block.strip().splitlines()
        match = re.search(r'https?://creativecommons\.org/(?:licenses|publicdomain)/\S+', block)
        if lines and match and lines[0].endswith('.mp3'):
            yield lines[0], match[0].replace('http://', 'https://', 1)


def archivos(path):
    for line in path.read_text(encoding='utf-8').splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip('*').removeprefix('./')
        yield int(Path(name).name.split('.')[0]), (name, digest)


def nombre_normalizado(name):
    plain = unicodedata.normalize('NFKD', name.casefold())
    return ''.join(c for c in plain if c.isalnum())


def candidatos(inputs, legacy):
    metadata = tsv(inputs / 'raw.meta.tsv')
    tags = tsv(inputs / 'raw_30s.tsv')
    license_data = dict(licencias(inputs / 'audio_licenses.txt'))
    audio = dict(archivos(inputs / 'raw_30s_audio-low_sha256_tracks.txt'))
    text = dict(letras_con_fuente(inputs / 'LyricWhiz.zip'))
    labels = list(GENEROS)
    artist_names = {}
    rows = []
    for key, row in tags.items():
        track_id = int(key.split('_', 1)[1])
        if key not in metadata or track_id not in audio or row[3] not in license_data or track_id not in text:
            continue
        meta = metadata[key]
        if not meta[3].strip() or not meta[4].strip():
            continue
        genre_tags = {tag[8:] for tag in row[5:] if tag.startswith('genre---')}
        genres = [i for i, options in enumerate(GENEROS.values()) if options & genre_tags]
        if track_id in legacy:
            genres = [labels.index(legacy[track_id]['genero'])]
        if not genres:
            continue
        file_name, digest = audio[track_id]
        key_artist = nombre_normalizado(meta[4]) or row[1]
        artist_id = artist_names.setdefault(key_artist, row[1])
        rows.append({
            'id': track_id, 'titulo': ' '.join(meta[3].split()),
            'artista': ' '.join(meta[4].split()), 'artista_id': artist_id,
            'letra': text[track_id], 'fuente_letra': f'{LETRAS}/{track_id}.json',
            'url_reproducir': f'https://widgets.jamendo.com/v3/track/{track_id}',
            'url_jamendo': f'https://www.jamendo.com/track/{track_id}',
            'licencia_audio': license_data[row[3]], 'url_audio': ARCHIVO + file_name,
            'sha256_audio': digest, 'etiquetas_originales': '|'.join(sorted(genre_tags)),
            'opciones': genres,
        })
    return rows


def asignar_cuotas(rows, limits, rng, legacy):
    if not rows or not any(limits):
        return []
    rows = list(rows)
    rng.shuffle(rows)
    rows.sort(key=lambda r: (r['id'] not in legacy, len(r['opciones'])))
    first_track = len(limits) + 1
    sink = first_track + len(rows)
    origins = [0] * len(limits)
    destinations = list(range(1, first_track))
    capacities = list(limits)
    for index, row in enumerate(rows, first_track):
        for genre in row['opciones']:
            if limits[genre]:
                origins.append(genre + 1)
                destinations.append(index)
                capacities.append(1)
        origins.append(index)
        destinations.append(sink)
        capacities.append(1)
    edges = coo_matrix((np.array(capacities, dtype=np.int32), (origins, destinations)),
                       shape=(sink + 1, sink + 1)).tocsr()
    graph = maximum_flow(edges, 0, sink).flow.tocsr()
    output = []
    for genre in range(len(limits)):
        by_genre = graph.getrow(genre + 1)
        output.extend((genre, rows[index - first_track]) for index, amount in
                      zip(by_genre.indices, by_genre.data) if index >= first_track and amount == 1)
    return output


def perfiles_artistas(rows):
    profiles = defaultdict(lambda: np.zeros(len(GENEROS)))
    for row in rows:
        profiles[row['artista_id']][row['opciones']] += 1
    total = np.sum(list(profiles.values()), axis=0)
    return {artist: profile / total for artist, profile in sorted(profiles.items())}


def separar_artistas(profiles, rng):
    remaining = np.tile(np.array([.7, .15, .15])[:, None], (1, len(GENEROS)))
    sorting = [(np.linalg.norm(profile) * rng.uniform(.85, 1.15), artist, profile)
               for artist, profile in profiles.items()]
    partitions = list(MINIMOS)
    membership = {}
    for _, artist, profile in sorted(sorting, reverse=True):
        scores = remaining @ profile + np.array([rng.uniform(0, .000001) for _ in partitions])
        index = int(np.argmax(scores))
        remaining[index] -= profile
        membership[artist] = partitions[index]
    return membership


def seleccionar(rows, profiles, legacy, semilla):
    rng = random.Random(semilla)
    membership = separar_artistas(profiles, rng)
    buckets = defaultdict(list)
    for row in rows:
        buckets[membership[row['artista_id']]].append(row)
    selected = []
    for partition, quantity in MINIMOS.items():
        pool = buckets[partition]
        counts = Counter(genre for row in pool for genre in row['opciones'])
        if min(counts.get(genre, 0) for genre in range(len(GENEROS))) < quantity:
            return None
        forced = [(row['opciones'][0], row) for row in pool if row['id'] in legacy]
        quotas = Counter(genre for genre, _ in forced)
        limits = [max(0, quantity - quotas[genre]) for genre in range(len(GENEROS))]
        remaining = [row for row in pool if row['id'] not in legacy]
        mandatory = asignar_cuotas(remaining, limits, rng, legacy)
        if len(mandatory) != sum(limits):
            return None
        used = {row['id'] for _, row in mandatory}
        quotas.update(genre for genre, _ in mandatory)
        remaining = [row for row in remaining if row['id'] not in used]
        rng.shuffle(remaining)
        remaining.sort(key=lambda row: len(row['opciones']))
        for row in remaining:
            genre = min(row['opciones'], key=lambda g: (quotas[g], g))
            quotas[genre] += 1
            mandatory.append((genre, row))
        selected.extend((genre, partition, row) for genre, row in forced + mandatory)
    return selected


def ordenar_para_muestra(rows):
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        buckets[row['genero'], row['particion']][row['artista_id']].append(row)
    rng = random.Random(41613)
    for (genre, partition), artists in sorted(buckets.items()):
        groups = list(artists.values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        for i in range(max(map(len, groups))):
            yield from (group[i] for group in groups if i < len(group))


def escribir(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fuentes', type=Path, required=True,
                        help='carpeta con raw_30s.tsv, raw.meta.tsv, manifiestos y LyricWhiz.zip')
    parser.add_argument('--salida', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--anterior', type=Path, help='CSV previo cuyos IDs se priorizan cuando son elegibles')
    args = parser.parse_args()
    legacy = {}
    if args.anterior:
        with args.anterior.open(encoding='utf-8-sig', newline='') as previous:
            legacy = {int(row['track_id']): row for row in csv.DictReader(previous)}
    pool = candidatos(args.fuentes, legacy)
    profiles = perfiles_artistas(pool)
    best = None
    for seed in range(20261121, 20261133):
        if selected := seleccionar(pool, profiles, legacy, seed):
            counts = Counter(genre for genre, _, _ in selected)
            if min(counts.values()) < 100:
                continue
            quality = (min(counts.values()), -max(counts.values()), -sum(value**2 for value in counts.values()))
            if best is None or quality > best[0]:
                best = quality, seed, selected
    if best is None:
        raise SystemExit('No se encontró reparto con las cuotas y separación de artistas.')
    _, seed, selected = best
    labels = list(GENEROS)
    rows = [{**row, 'genero': labels[genre], 'particion': partition} for genre, partition, row in selected]
    assert all(count >= MINIMOS[partition] for (genre, partition), count in
               Counter((row['genero'], row['particion']) for row in rows).items())
    assert len({row['id'] for row in rows}) == len(rows) == len(pool)
    assert set(legacy) <= {row['id'] for row in rows}
    assert all(row['letra'].strip() and row['fuente_letra'] and row['url_reproducir'] for row in rows)
    assert len({(row['artista_id'], row['particion']) for row in rows}) == len({row['artista_id'] for row in rows})
    catalog = sorted(rows, key=lambda row: (row['genero'].casefold(), row['artista'].casefold(), row['id']))
    args.salida.mkdir(parents=True, exist_ok=True)
    escribir(args.salida / 'upspotify_con_letras.csv', CATALOGO, catalog)
    escribir(args.salida / 'metadatos_entrenamiento.csv', MODELO, ordenar_para_muestra(rows))
    info = {'semilla': seed, 'canciones': len(rows), 'artistas': len({row['artista_id'] for row in rows}),
            'canciones_con_letra': len(rows), 'pistas_reutilizadas_del_catalogo_previo': len(legacy),
            'distribucion': dict(sorted(Counter(row['genero'] for row in rows).items())),
            'particiones': dict(Counter(row['particion'] for row in rows))}
    (args.salida / 'resumen_catalogo.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
