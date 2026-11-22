"""Construye un CSV de fichas musicales verificadas de Apple para Ecuador."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from itertools import batched
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import parse_qs, urlsplit

from obtener_catalogo_conocido import BASE, REPERTORIO, SEED, cargar_repertorio, fetch, norm


VARIANT = re.compile(
    r'\b(?:karaok[eé]|tribute to|soundcheck|interview|entrevista|commentary|audio commentary|'
    r'demo version|rehearsal|acapella|a cappella|live\s+(?:at|in|from|version|recorded)|en vivo|en directo)\b', re.I,
)
REISSUE = re.compile(r'\b(?:remaster\w*|anniversary|greatest hits|best of|deluxe|compilation|edici[oó]n especial)\b', re.I)
CLASSICAL_GENERIC = re.compile(r'^(?:[IVX]+\.?\s*)?(?:allegro|andante|adagio|presto|largo|moderato|scherzo|rondo|menuetto|minuet)\b', re.I)
CLASSICAL_COMPILATION = re.compile(r'\b(?:classics for children|classical peaceful piano)\b', re.I)
BRACKETED_VERSION = re.compile(r'\s*[\[(](?:[^\])]*\b(?:aniversario|anniversary|re-?edici[oó]n)\b[^\])]*|\d{2}\s+a[ñn]os)[\])]\s*$', re.I)
BAD_BRACKET = re.compile(r'[\[(]\s*(?:live|version en vivo|directo)(?=[\s\])])', re.I)
SUFFIX = re.compile(
    r'(?:\s*[\[(](?:[^)\]]*\b(?:remaster\w*|feat\.?|ft\.?|single version|album version|'
    r'radio edit|original version|deluxe edition|bonus track|bonus version)\b[^)\]]*)[\])]|'
    r'\s*[-–]\s*(?:\d{4}\s+)?(?:remaster\w*|radio edit|single version).*)\s*$', re.I,
)
PRIORITY_ARTISTS = ('Poison', 'Alice Cooper', 'Bajo Sueños', 'WarCry', 'Rata Blanca')
FAVORITES = {
    'Poison': ('Every Rose Has Its Thorn', 'Nothin’ But a Good Time', 'Talk Dirty to Me'),
    'Alice Cooper': ('Poison', "School's Out", 'Feed My Frankenstein'),
    'Bajo Sueños': ('Nada de Amor', 'Dama Imaginaria', 'Como Olvidarte', 'Esta Noche', 'La Silueta de Tu Sombra'),
    'WarCry': ('La Vida en un Beso', 'El Más Triste Adiós', 'Perdido', 'El Guardián de Troya', 'Tú Mismo'),
    'Rata Blanca': ('Mujer Amante', 'Aún Estás en Mis Sueños', 'La Leyenda del Hada y el Mago', 'Talismán', 'El Sueño de la Gitana'),
}
CREDIT_ALIASES = {'Los Brillantes': 'Trío Los Brillantes', 'Hermanos Miño Naranjo': 'Hnos. Miño Naranjo'}


def clave_titulo(title):
    while (clean := SUFFIX.sub('', title)) != title:
        title = clean
    return norm(re.split(r'\s+(?:feat\.?|ft\.)\s+', title, maxsplit=1, flags=re.I)[0])


FAVORITE_ORDER = {
    artist: {clave_titulo(title): place for place, title in enumerate(tracks)}
    for artist, tracks in FAVORITES.items()
}


def artist_ids(confirmed, sources):
    mapping = {ident: norm(artist) for artist, ident in SEED.items()}
    for path in sources:
        for artist, ident in json.loads(path.read_text(encoding='utf-8-sig')).items():
            if str(ident).isdecimal():
                mapping.setdefault(int(ident), norm(artist))
    for artist, ident in confirmed.items():
        mapping.setdefault(ident, artist)
    return mapping


def interleave(ids, artists):
    groups = defaultdict(deque)
    for ident, name in ids.items():
        groups[artists[name]['categoria']].append(ident)
    keys = sorted(groups, key=lambda key: (key not in ('Rock de los 80', 'Música clásica'), key))
    while keys:
        for key in keys:
            yield groups[key].popleft()
        keys = [key for key in keys if groups[key]]


def fetch_group(group, cache):
    key = ','.join(map(str, group))
    results = fetch('lookup', {'id': key, 'country': 'EC', 'entity': 'song', 'limit': 160}, cache, f'expansion-ec-{key}')
    return group, len(results)


def download_candidates(ids, artists, max_groups, cache):
    covered = {int(raw) for path in cache.glob('expansion-ec-*.json')
               for raw in path.stem.rsplit('-', 1)[-1].split(',') if raw.isdecimal()}
    uncovered = {ident: name for ident, name in ids.items() if ident not in covered and name in artists}
    required = [SEED[name] for name in PRIORITY_ARTISTS if SEED[name] in uncovered]
    for ident in required:
        del uncovered[ident]
    order = [*required, *interleave(uncovered, artists)]
    groups = list(batched(order, 7))[:max_groups]
    with ThreadPoolExecutor(max_workers=4) as executor:
        for future in as_completed(executor.submit(fetch_group, group, cache) for group in groups):
            group, count = future.result()
            print(f'Apple Ecuador: {len(group)} artistas solicitados y {count} fichas recibidas.', flush=True)


def track_key(row):
    title = clave_titulo(BRACKETED_VERSION.sub('', row['titulo']))
    if row['genero'] in ('Clásica', 'Clásica moderna') and CLASSICAL_GENERIC.match(row['titulo']):
        title = norm(row['album']) + ':' + title
    return str(row['id_artista_apple']), title


def link_apple(track, ident):
    parts = urlsplit(track.get('trackViewUrl', ''))
    if parts.netloc != 'music.apple.com' or parts.scheme != 'https' or not parts.path.startswith('/ec/'):
        return ''
    if '/album/' in parts.path and ident in parse_qs(parts.query).get('i', []):
        return f'https://music.apple.com{parts.path}?i={ident}'
    if '/song/' in parts.path and parts.path.rsplit('/', 1)[-1] == ident:
        return f'https://music.apple.com{parts.path}'
    return ''


def apple_cover(value):
    url = urlsplit(value)
    return url.scheme == 'https' and (url.hostname or '').endswith('.mzstatic.com') and not url.username


def record(item, artist):
    if item.get('kind') != 'song':
        return None
    song_id = str(item.get('trackId', ''))
    title = ' '.join(item.get('trackName', '').split())
    credit = ' '.join(item.get('artistName', '').split())
    album = ' '.join(item.get('collectionName', '').split())
    provider_genre = item.get('primaryGenreName', '')
    cover = item.get('artworkUrl100', '')
    if not song_id.isdecimal() or not (title and credit and album and provider_genre and apple_cover(cover)):
        return None
    if item.get('trackExplicitness') == 'cleaned' or any(VARIANT.search(s) or BAD_BRACKET.search(s) for s in (title, album)):
        return None
    main_credit = re.split(r'\s+[–—]\s+', credit, maxsplit=1)[0]
    name = artist['artista']
    known_credits = {norm(name), norm(CREDIT_ALIASES.get(name, '')), *map(norm, artist.get('aliases', []))}
    exact_artist = norm(main_credit) in known_credits
    category, genre = artist['categoria'], artist['genero']
    provider_key = norm(provider_genre)
    if any(word in provider_key for word in ('spokenword', 'audiolibro', 'comedy', 'comedia', 'karaoke', 'podcast', 'entrevista')):
        return None
    classical = genre.startswith('Clásica')
    if not exact_artist and not classical and not any(symbol in credit for symbol in ('&', ',', ' feat. ', ' x ', ' X ', ' y ')):
        return None
    if classical and not any(word in provider_key for word in ('classic', 'clasic', 'opera', 'orchestr', 'orquest')):
        return None
    if classical and CLASSICAL_COMPILATION.search(album):
        return None
    if classical and artist['subgenero'].startswith('Compositores'):
        surname = norm(name.rsplit(' ', 1)[-1])
        if len(surname) > 2 and surname not in norm(f'{title} {album}'):
            return None
    runtime = item.get('trackTimeMillis') or 0
    if runtime < (20000 if classical else 55000):
        return None
    link = link_apple(item, song_id)
    if not link:
        return None
    edition = item.get('releaseDate', '')[:10]
    year = int(edition[:4]) if edition[:4].isdigit() else 0
    if category == 'Rock de los 80' and not 1980 <= year <= 1989:
        category = 'Rock clásico' if genre == 'Rock' else genre
    if genre in ('Rock', 'Metal') and 1980 <= year <= 1989 and category in ('Rock clásico', 'Hard rock', 'Metal', 'Rock de los 80'):
        category = 'Rock de los 80'
    row = {
        'id_apple': song_id, 'id_artista_apple': str(item['artistId']), 'titulo': title,
        'artista': name, 'artista_acreditado': credit, 'album': album, 'categoria': category,
        'genero': genre, 'subgenero': artist['subgenero'], 'genero_apple': provider_genre,
        'criterio_genero': 'curaduría por artista y metadata del catálogo',
        'duracion_s': str(round(runtime / 1000, 1)), 'fecha_edicion': edition, 'particion': 'catálogo',
        'url_cancion': link, 'url_reproductor': link.replace('https://music.apple.com/', 'https://embed.music.apple.com/', 1),
        'url_portada': cover, 'estado_letra': 'pendiente de fuente autorizada',
        'estado_audio_entrenamiento': 'requiere audio autorizado',
    }
    favorite_order = FAVORITE_ORDER.get(name, {}).get(clave_titulo(title), 1000)
    return ((favorite_order, not exact_artist,
             bool(REISSUE.search(title) or BRACKETED_VERSION.search(title)), bool(REISSUE.search(album)), edition or '9999'), row)


def write_catalog(dest, fields, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, encoding='utf-8', newline='', mode='w', delete=False) as file:
        temporary = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            file.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def assemble(base, dest, artists, ids, sources, target):
    with base.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    seen_ids = {row['id_apple'] for row in rows}
    seen_keys = {track_key(row) for row in rows}
    candidates = defaultdict(dict)
    for path in sources:
        payload = json.loads(path.read_text(encoding='utf-8-sig'))
        records = payload.get('canciones', []) if isinstance(payload, dict) else payload
        for item in records:
            raw_id = str(item.get('artistId', ''))
            name = ids.get(int(raw_id)) if raw_id.isdecimal() else None
            if name not in artists:
                continue
            parsed = record(item, artists[name])
            if not parsed:
                continue
            quality, row = parsed
            key = track_key(row)
            if not key[1] or key in seen_keys or row['id_apple'] in seen_ids:
                continue
            variants = candidates[name]
            if key not in variants or quality < variants[key][0]:
                variants[key] = quality, row
    print(f'Candidatas adicionales: {sum(len(variants) for variants in candidates.values())}.', flush=True)
    queues = deque(deque(row for _, row in sorted(variants.values(), key=lambda pair: pair[0]))
                   for variants in candidates.values() if variants)
    while queues and len(rows) < target:
        queue = queues.popleft()
        row = queue.popleft()
        if queue:
            queues.append(queue)
        track_id = row['id_apple']
        key = track_key(row)
        if track_id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(track_id)
        seen_keys.add(key)
        rows.append(row)
    write_catalog(dest, fields, rows)
    artists_count = len({row['artista'] for row in rows})
    categories_count = len({row['categoria'] for row in rows})
    print(f'Pistas: {len(rows)}. Artistas: {artists_count}. Categorías: {categories_count}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=BASE, help='CSV base sin letras')
    parser.add_argument('--repertorio', type=Path, default=REPERTORIO, help='TSV de artistas y categorías')
    parser.add_argument('--repertorio-json', type=Path, action='append', default=[], help='Lista adicional de artistas en JSON')
    parser.add_argument('--directorio', type=Path, default=Path('datos_apple'), help='Directorio de los JSON de procedencia')
    parser.add_argument('--cache', type=Path, help='Directorio de caché. Por defecto, <directorio>/cache.')
    parser.add_argument('--ids', type=Path, action='append', default=[], help='JSON adicional con nombres e identificadores de artistas')
    parser.add_argument('--fuente', type=Path, action='append', default=[], help='JSON adicional de canciones')
    parser.add_argument('--salida', type=Path, help='CSV de salida. Por defecto, <directorio>/catalogo_ampliado.csv.')
    parser.add_argument('--total', type=int, default=20000, help='Total objetivo de filas contando el CSV base')
    parser.add_argument('--descargar', action='store_true', help='Busca fichas adicionales en iTunes Search API')
    parser.add_argument('--lotes', type=int, default=40, help='Máximo de lotes para --descargar')
    args = parser.parse_args()
    cache = args.cache or args.directorio / 'cache'
    output = args.salida or args.directorio / 'catalogo_ampliado.csv'
    if output.resolve() == args.base.resolve():
        parser.error('La salida debe ser distinta del CSV base.')
    if args.total < 1 or args.lotes < 1:
        parser.error('--total y --lotes deben ser mayores que cero.')

    artists, confirmed = cargar_repertorio(args.base, args.repertorio, args.repertorio_json)
    mappings = [args.directorio / name for name in ('apple_artistas_confirmados.json', 'apple_artistas_diversidad.json', 'apple_artistas_expansion.json')]
    ids = artist_ids(confirmed, [*(path for path in mappings if path.is_file()), *args.ids])
    if args.descargar:
        download_candidates(ids, artists, args.lotes, cache)
    metadata = [args.directorio / name for name in ('apple_canciones_ec.json', 'apple_adicionales_ec.json')]
    sources = [*(path for path in metadata if path.is_file()), *args.fuente,
               *sorted(cache.glob('expansion-ec-*.json')), *sorted(cache.glob('lookup-ec-125-*.json'))]
    if not sources:
        parser.error('Faltan fichas JSON. Ejecuta obtener_catalogo_conocido.py o indica --fuente.')
    assemble(args.base, output, artists, ids, dict.fromkeys(sources), args.total)


if __name__ == '__main__':
    main()
