"""Incorpora letras de Jam-ALT y pistas FMA con URLs de audio verificadas."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from construir_dataset import GENEROS, licencias, nombre_normalizado, tsv


COLUMNAS = ['id', 'titulo', 'artista', 'genero', 'letra', 'fuente_letra', 'tipo_letra',
            'url_reproducir', 'url_cancion', 'licencia_audio', 'tipo_reproduccion']


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def identity(row):
    return nombre_normalizado(row['artista']), nombre_normalizado(row['titulo'])


def jam_alt(path, sources, rows):
    updated = added = 0
    ids = {row['id']: row for row in rows}
    originals = tsv(sources / 'raw.meta.tsv')
    tags = tsv(sources / 'raw_30s.tsv')
    licenses = dict(licencias(sources / 'audio_licenses.txt'))
    seen = {identity(row) for row in rows}
    counts = Counter(row['genero'] for row in rows)
    for track, value in json.loads(path.read_text(encoding='utf-8')).items():
        if not track.isascii() or not track.isdecimal() or not value['letra'].strip():
            continue
        if urlsplit(value['fuente_letra']).netloc != 'huggingface.co':
            continue
        review = {'letra': ' '.join(value['letra'].split()), 'fuente_letra': value['fuente_letra'],
                  'tipo_letra': 'Jam-ALT, revisión humana'}
        if track in ids:
            ids[track].update(review)
            updated += 1
            continue
        key = f'track_{int(track):07d}'
        if key not in tags or key not in originals:
            continue
        raw, meta = tags[key], originals[key]
        selection = {tag[8:] for tag in raw[5:] if tag.startswith('genre---')}
        groups = [genre for genre, labels in GENEROS.items() if labels & selection]
        if not groups or raw[3] not in licenses:
            continue
        label = min(groups, key=counts.get)
        item = {'id': track, 'titulo': ' '.join(meta[3].split()), 'artista': ' '.join(meta[4].split()),
                'genero': label, 'url_reproducir': f'https://widgets.jamendo.com/v3/track/{track}',
                'url_cancion': f'https://www.jamendo.com/track/{track}', 'licencia_audio': licenses[raw[3]],
                'tipo_reproduccion': 'embed', **review}
        if not (item['titulo'] and item['artista']) or identity(item) in seen:
            continue
        rows.append(item)
        seen.add(identity(item))
        counts[label] += 1
        added += 1
    return updated, added


def free_music_archive(path, rows):
    ids = {row['id'] for row in rows}
    seen = {identity(row) for row in rows}
    added = 0
    for row in read_csv(path):
        audio = urlsplit(row['url_reproducir'])
        track = urlsplit(row['url_cancion'])
        if (row['id'] in ids or identity(row) in seen or not row['letra'].strip()
                or row['genero'] not in GENEROS or row['tipo_reproduccion'] != 'audio'
                or audio.scheme != 'https' or audio.netloc != 'freemusicarchive.org'
                or not audio.path.startswith('/track/') or not audio.path.endswith('/stream/')
                or track.scheme != 'https' or track.netloc != 'freemusicarchive.org'
                or re.search(r'\b(?:cover|karaoke|originally by)\b', row['titulo'], re.IGNORECASE)):
            continue
        text = re.sub(r'\[[^\[\]]{1,180}\]', ' ', row['letra'])
        text = re.sub(r'\(([^()]{1,220})\)', lambda m: ' ' if re.search(
            r'\b(?:solo|instrumental|guitars?|piano|groove|drums?|bassline|strings|synth|chorus|verse|intro|outro|bridge|music|fades?)\b',
            m[1], re.IGNORECASE) else m[0], text)
        text = ' '.join(text.split())
        if len(re.findall(r'[^\W\d_]+', text)) < 60:
            continue
        rows.append({**row, 'letra': text, 'tipo_letra': 'FMA Labeled, transcripción automática'})
        seen.add(identity(row))
        ids.add(row['id'])
        added += 1
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--salida', type=Path, required=True)
    parser.add_argument('--fma', type=Path)
    parser.add_argument('--jam-alt', type=Path)
    parser.add_argument('--fuentes', type=Path)
    args = parser.parse_args()
    rows = [{**row, 'tipo_reproduccion': 'embed', 'url_cancion': row['url_jamendo'],
             'tipo_letra': 'MulJam, transcripción automática'} for row in read_csv(args.base)]
    rev, new = jam_alt(args.jam_alt, args.fuentes, rows) if args.jam_alt else (0, 0)
    fma = free_music_archive(args.fma, rows) if args.fma else 0
    if len({row['id'] for row in rows}) != len(rows) or any(not row.get(field, '').strip() for row in rows for field in COLUMNAS):
        raise ValueError('El catálogo tiene IDs repetidos o campos vacíos.')
    rows.sort(key=lambda r: (r['genero'].casefold(), r['artista'].casefold(), r['id']))
    with args.salida.open('w', encoding='utf-8-sig', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=COLUMNAS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'canciones': len(rows), 'artistas_por_nombre': len({identity(row)[0] for row in rows}),
                      'generos': dict(sorted(Counter(row['genero'] for row in rows).items())),
                      'pistas_fma': fma, 'jam_alt_nuevas': new, 'jam_alt_actualizadas': rev,
                      'tipos_letra': dict(Counter(row['tipo_letra'] for row in rows))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
