"""Consulta metadatos musicales en iTunes Search API y guarda los resultados JSON."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock
import time
import unicodedata
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
BASE = HERE / 'catalogo_artistas_conocidos.csv'
REPERTORIO = HERE / 'artistas_expansion.tsv'
SEED = {
    'Metallica': 3996865, 'AC/DC': 5040714, 'Iron Maiden': 546381, 'Rammstein': 408932,
    'Daddy Yankee': 25514958, 'Don Omar': 65630139, 'Tito El Bambino': 76542401,
    'Poison': 490189, 'Alice Cooper': 393703, 'Bajo Sueños': 1033597558,
    'WarCry': 251858843, 'Rata Blanca': 220147921,
}
INTERVALO_API = 3.35
_solicitudes = Lock()
_ultima_solicitud = 0.0


def norm(text):
    value = unicodedata.normalize('NFKD', text.casefold())
    return ''.join(char for char in value if char.isalnum())


def cargar_repertorio(base, repertorio, adicionales=()):
    """Conserva las categorías de la base y añade los artistas del repertorio."""
    artists = {}
    ids = defaultdict(Counter)
    for path in adicionales:
        for artist in json.loads(path.read_text(encoding='utf-8-sig')):
            artists.setdefault(norm(artist['artista']), artist)
    with base.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            key = norm(row['artista'])
            artists.setdefault(key, {field: row[field] for field in ('artista', 'categoria', 'genero', 'subgenero')})
            if row['id_artista_apple'].isdecimal():
                ids[key][int(row['id_artista_apple'])] += 1
    with repertorio.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file, delimiter='\t'):
            row['aliases'] = (row.get('aliases') or '').split('|')
            artists.setdefault(norm(row['artista']), row)
    confirmed = {key: counts.most_common(1)[0][0] for key, counts in ids.items()}
    return artists, confirmed


def guardar_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, encoding='utf-8', mode='w', delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch(endpoint, params, cache, name):
    """Reutiliza cada respuesta y limita las llamadas entre todos los hilos."""
    global _ultima_solicitud
    safe = re.sub(r'[^A-Za-z0-9,._-]', '_', name)
    path = cache / (safe + '.json')
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    url = f'https://itunes.apple.com/{endpoint}?{urlencode(params)}'
    request = Request(url, headers={'User-Agent': 'UPSpotify-Catalogo-Academico/1.0', 'Accept': 'application/json'})
    for attempt in range(2):
        with _solicitudes:
            time.sleep(max(0, INTERVALO_API - (time.monotonic() - _ultima_solicitud)))
            _ultima_solicitud = time.monotonic()
        try:
            with urlopen(request, timeout=32) as source:
                results = json.load(source)['results']
            guardar_json(path, results)
            return results
        except (OSError, ValueError, KeyError) as error:
            if attempt:
                print(f'No se pudo consultar {name}: {error}', flush=True)
                return []
            time.sleep(2)
    return []


def discover(artist, cache):
    name = artist['artista']
    if name in SEED:
        return SEED[name]
    key = norm(name)
    aliases = {key, *(norm(alias) for alias in artist.get('aliases', []) if alias)}
    params = {'term': name, 'country': 'US', 'media': 'music', 'entity': 'musicArtist', 'limit': 30}
    for candidate in fetch('search', params, cache, f'artist-us-{key}'):
        if norm(candidate.get('artistName', '')) in aliases and candidate.get('artistId'):
            return int(candidate['artistId'])
    params.update(country='EC', entity='song', limit=65)
    songs = fetch('search', params, cache, f'songs-ec-{key}')
    ids = Counter(int(song['artistId']) for song in songs
                  if song.get('artistId') and norm(song.get('artistName', '')) in aliases)
    return ids.most_common(1)[0][0] if ids else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE, help='CSV base con artistas e identificadores confirmados')
    parser.add_argument('--repertorio', type=Path, default=REPERTORIO, help='TSV de artistas y sus categorías')
    parser.add_argument('--repertorio-json', type=Path, action='append', default=[], help='Lista adicional de artistas en JSON')
    parser.add_argument('--artista', action='append', help='Consulta solo este artista del repertorio. Se puede repetir.')
    parser.add_argument('--directorio', type=Path, default=Path('datos_apple'), help='Directorio de los JSON de salida')
    parser.add_argument('--cache', type=Path, help='Directorio de caché. Por defecto, <directorio>/cache.')
    args = parser.parse_args()
    cache = args.cache or args.directorio / 'cache'
    artists, confirmed = cargar_repertorio(args.base, args.repertorio, args.repertorio_json)
    keys = list(dict.fromkeys(map(norm, args.artista))) if args.artista else artists
    missing = [key for key in keys if key not in artists]
    if missing:
        parser.error('Artistas fuera del repertorio: ' + ', '.join(missing))

    names = {}
    for key in keys:
        artist = artists[key]
        name = artist['artista']
        ident = SEED.get(name) or confirmed.get(key) or discover(artist, cache)
        if ident:
            names[name] = ident
        else:
            print(f'Sin identificador confirmado: {name}', flush=True)
    guardar_json(args.directorio / 'apple_artistas_confirmados.json', names)
    ids = list(dict.fromkeys(names.values()))
    songs = []
    for start in range(0, len(ids), 7):
        group = ids[start:start + 7]
        key = ','.join(map(str, group))
        records = fetch('lookup', {'id': key, 'country': 'EC', 'entity': 'song', 'limit': 90}, cache, f'lookup-ec-{key}')
        songs.extend(row for row in records if row.get('kind') == 'song')
        print(f'Ecuador: lote consultado ({len(group)} ID).', flush=True)
    guardar_json(args.directorio / 'apple_canciones_ec.json', songs)
    print(f'Artistas identificados: {len(names)}. Fichas recibidas: {len(songs)}.', flush=True)


if __name__ == '__main__':
    main()
