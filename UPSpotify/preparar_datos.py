"""Prepara audio de investigación y transcripciones para el catálogo UPSpotify."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
LYRIC_COMMIT = '0b66527ed2f7ade13944b43364de403f8d99e638'
LYRIC_URL = f'https://codeload.github.com/zhuole1025/LyricWhiz/zip/{LYRIC_COMMIT}'
PARTITIONS = ('entrenamiento', 'validacion', 'prueba')


def read_catalog(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def checksum(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def download(url, destination, expected=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and (expected is None or checksum(destination) == expected):
        return
    pending = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(3):
        address = f'{url}?download=1' if expected is not None and attempt > 0 else url
        request = Request(address, headers={'User-Agent': 'UPSpotify Academic Dataset / 1.0'})
        try:
            with urlopen(request, timeout=60) as source, pending.open('wb') as target:
                shutil.copyfileobj(source, target)
            if expected is not None and checksum(pending) != expected:
                raise ValueError('el SHA-256 difiere del manifiesto MTG')
            pending.replace(destination)
            return
        except URLError as exc:
            temporary = not isinstance(exc, HTTPError) or exc.code in (429, 500, 502, 503, 504)
            if not temporary or attempt == 2:
                raise
            time.sleep(0.75 * (attempt + 1))
        finally:
            pending.unlink(missing_ok=True)


def prepare_audio(args, rows):
    selected = []
    counts = Counter()
    wanted_genres = {genre.casefold() for genre in args.genero or ()}
    for row in rows:
        if args.particion and row['particion'] not in args.particion:
            continue
        if wanted_genres and row['genero'].casefold() not in wanted_genres:
            continue
        key = row['genero'], row['particion']
        if args.por_genero and counts[key] >= args.por_genero:
            continue
        counts[key] += 1
        selected.append(row)
    if not selected:
        raise ValueError('no hay pistas para la selección indicada')

    def download_track(row):
        track_id = row['track_id']
        url = row['url_audio_investigacion']
        parts = urlsplit(url)
        expected_suffix = f'/{track_id}.low.mp3'
        if not (track_id.isdecimal() and parts.scheme == 'https' and parts.netloc == 'cdn.freesound.org'
                and parts.path.startswith('/mtg-jamendo/raw_30s/audio-low/')
                and parts.path.endswith(expected_suffix) and not parts.query and not parts.fragment
                and re.fullmatch(r'[a-f0-9]{64}', row['sha256_audio'])):
            return f'{track_id}: URL o checksum inválidos'
        try:
            download(url, args.destino / PurePosixPath(parts.path).name, row['sha256_audio'])
        except (OSError, ValueError) as exc:
            return f'{track_id}: {exc}'
        return None

    with ThreadPoolExecutor(max_workers=args.trabajadores) as pool:
        errors = [error for error in pool.map(download_track, selected) if error]
    print(f'{len(selected) - len(errors)}/{len(selected)} archivos de audio verificados en {args.destino}')
    if errors:
        raise SystemExit('\n'.join(errors))


def prepare_lyrics(args, rows):
    download(LYRIC_URL, args.zip_origen)
    directory = f'LyricWhiz-{LYRIC_COMMIT}/MulJam/train'
    args.destino.parent.mkdir(parents=True, exist_ok=True)
    pending = args.destino.with_suffix(args.destino.suffix + '.part')
    try:
        with ZipFile(args.zip_origen) as source, pending.open('w', encoding='utf-8', newline='\n') as output:
            for row in rows:
                track_id = int(row['track_id'])
                transcript = json.loads(source.read(f'{directory}/{track_id}.json'))['output']
                item = {'track_id': track_id, 'transcripcion_automatica': transcript,
                        'referencia': row['referencia_transcripcion']}
                output.write(json.dumps(item, ensure_ascii=False, separators=(',', ':')) + '\n')
        pending.replace(args.destino)
    finally:
        pending.unlink(missing_ok=True)
    print(f'{len(rows)} transcripciones en {args.destino}. Fuente: MulJam/LyricWhiz, CC BY-NC-SA.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogo', type=Path, default=ROOT / 'catalogo_upspotify.csv')
    commands = parser.add_subparsers(dest='command', required=True)
    audio = commands.add_parser('audio', help='descarga MP3 desde el archivo académico MTG y verifica SHA-256')
    audio.add_argument('--destino', type=Path, default=ROOT / 'audio')
    audio.add_argument('--particion', action='append', choices=PARTITIONS)
    audio.add_argument('--genero', action='append', help='valor de la columna genero; se puede repetir')
    audio.add_argument('--por-genero', type=int, help='máximo de pistas por género y partición en esta descarga')
    audio.add_argument('--trabajadores', type=int, choices=range(1, 13), default=6, metavar='1-12')
    lyrics = commands.add_parser('letras', help='obtiene el texto de MulJam para embeddings y fragmentos')
    lyrics.add_argument('--zip-origen', type=Path, default=ROOT / 'LyricWhiz.zip')
    lyrics.add_argument('--destino', type=Path, default=ROOT / 'transcripciones_locales.jsonl')
    args = parser.parse_args()
    if args.command == 'audio' and args.por_genero is not None and args.por_genero < 1:
        parser.error('--por-genero debe ser mayor que cero')
    rows = read_catalog(args.catalogo)
    if args.command == 'audio':
        prepare_audio(args, rows)
    else:
        prepare_lyrics(args, rows)


if __name__ == '__main__':
    main()
