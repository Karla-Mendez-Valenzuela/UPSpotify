"""Abre la demo web de UPSpotify con búsquedas, reproducción y predicción local."""

import argparse
from collections import defaultdict
import csv
from difflib import SequenceMatcher
from functools import partial
from hashlib import blake2s
from heapq import nsmallest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from itertools import chain, islice
import json
import os
from pathlib import Path
import re
import ssl
from urllib.parse import parse_qs, quote, urlsplit
from xml.sax.saxutils import escape

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, strip_accents_unicode
from threadpoolctl import threadpool_limits

from busqueda_embeddings import EmbeddingsNoDisponibles, IndiceEmbeddings
from busqueda_voz import IDIOMAS, MAX_BYTES as MAX_VOZ_BYTES, ReconocimientoOcupado, transcribir_subida
from modelo_genero import resultado_genero
from rasgos_audio import VERSION_RASGOS, extraer_rasgos


HERE = Path(__file__).resolve().parent
CATALOGO_CONOCIDO = HERE.parent / 'catalogo_artistas_conocidos.csv'
MAX_AUDIO_BYTES = 16 * 1024 * 1024
METODOS_BUSQUEDA = ('coseno', 'llm')
POR_PAGINA = 24
ALIAS_ARTISTAS = {
    'acdc': ('ACDC',), 'daddyyankee': ('Daddy Yanki',), 'ironmaiden': ('Ironmaiden',),
    'titoelbambino': ('Tito Bambino',), 'cafetacvba': ('Café Tacuba',),
    'losangelesazules': ('Ángeles Azules',), 'donmedardoysusplayers': ('Don Medardo',),
    'warcry': ('Warcray',),
}
EDICIONES = re.compile(
    r'\s*(?:[\[(](?=[^\])]*(?:remaster|versi[oó]n\s+(?:de\s+)?estudio|radio edit|single version|album version|feat\.?\s|ft\.?\s))[^\])]*[\])]|'
    r'[-–]\s*(?:\d{4}\s+)?(?:remaster\w*|radio edit|single version).*)\s*$', re.IGNORECASE,
)
COMANDO_VOZ = re.compile(
    r'^(?:por favor |please )?'
    r'(?:busca(?:r|me)?|encuentra|pon(?:me)?|reproduce|quiero escuchar|search for|look for|find|play) '
    r'(?:(?:la cancion|el tema|the song) )?'
)
SWEETALERT_JS = 'sweetalert2-11.26.25.all.min.js'


def normalizar(text):
    return ' '.join(strip_accents_unicode(text.casefold()).split())


def clave_exacta(text):
    return ''.join(char for char in normalizar(text) if char.isalnum())


def palabras(text):
    return tuple(re.findall(r'[^\W_]+', normalizar(text)))


def acortar_consulta(text):
    if len(text) <= 250:
        return text
    space = text.rfind(' ', 0, 251)
    return text[:space if space > 0 else 250]


def coinciden_prefijos(query, words):
    return len(query) <= len(words) and all(word.startswith(part) for part, word in zip(query, words))


def coinciden_palabras_aproximadas(query, words):
    return all(any(word.startswith(part) or (
        len(word) >= max(3, len(part) - 2) and SequenceMatcher(None, part, word).ratio() >= .60
    ) for word in words) for part in query)


def titulo_base(title):
    while (clean := EDICIONES.sub('', title)) != title:
        title = clean
    return title


def catalogo_apple(rows):
    normalized = []
    for row in rows:
        identifier = row['id_apple']
        embed = urlsplit(row['url_reproductor'])
        record = urlsplit(row['url_cancion'])
        if (not re.fullmatch(r'[0-9]+', identifier) or not row['titulo'].strip() or not row['artista'].strip()
                or not row['categoria'].strip() or embed.scheme != 'https' or embed.netloc != 'embed.music.apple.com'
                or record.scheme != 'https' or record.netloc != 'music.apple.com'
                or (embed.path, embed.query) != (record.path, record.query)
                or identifier != (parse_qs(embed.query).get('i') or [embed.path.rsplit('/', 1)[-1]])[0]):
            raise ValueError('El catálogo de artistas conocidos contiene una ficha inválida.')
        lyric = (row.get('letra') or '').strip()
        lyric_kind = row.get('estado_letra', '')
        if lyric and lyric_kind not in ('fragmento autorizado', 'texto autorizado'):
            lyric_kind = 'texto importado'
        normalized.append({**row, 'id': f'apple_{identifier}', 'letra': lyric,
                           'fuente_letra': (row.get('fuente_letra') or '').strip(),
                           'tipo_letra': lyric_kind,
                           'url_reproducir': row['url_reproductor'], 'licencia_audio': '', 'tipo_reproduccion': 'apple'})
    return normalized


def fragmento(letra, consulta=''):
    words = letra.split()
    query = palabras(consulta)
    position = 0
    context = 3
    if words and query:
        indexed = [(token, index) for index, word in enumerate(words) for token in palabras(word)]
        tokens = tuple(token for token, _ in indexed)
        match = next((i for i in range(len(tokens) - len(query) + 1) if tokens[i:i + len(query)] == query), None)
        if match is not None:
            position = indexed[match][1]
            context = max(0, min(3, 8 - len(query)))
        else:
            terms = set(query)
            position = next((index for token, index in indexed if token in terms), 0)
    first = max(0, position - context)
    last = first + 8
    return ('… ' if first else '') + ' '.join(words[first:last]) + (' …' if last < len(words) else '')


class Catalogo:
    def __init__(self, csv_path, model_path, cover_path):
        self.nombre_csv = csv_path.name
        self.contenido_csv = csv_path.read_bytes()
        with io.TextIOWrapper(io.BytesIO(self.contenido_csv), encoding='utf-8-sig', newline='') as source:
            self.rows = list(csv.DictReader(source))
        if not self.rows:
            raise ValueError('El catálogo de canciones está vacío.')
        try:
            self.indice_llm = IndiceEmbeddings(csv_path, contenido_csv=self.contenido_csv)
        except EmbeddingsNoDisponibles:
            self.indice_llm = None
        self.comercial = 'id_apple' in self.rows[0]
        if self.comercial:
            self.rows = catalogo_apple(self.rows)
        elif any(not (row['letra'].strip() and row['fuente_letra'] and row['url_reproducir']) for row in self.rows):
            raise ValueError('El catálogo de letras debe incluir texto, fuente y reproducción.')
        self.con_fragmento = sum(bool(row['letra']) and row.get('tipo_letra') == 'fragmento autorizado' for row in self.rows)
        self.by_id = {row['id']: i for i, row in enumerate(self.rows)}
        if len(self.by_id) != len(self.rows):
            raise ValueError('El catálogo contiene identificadores duplicados.')
        self.covers = json.loads(cover_path.read_text(encoding='utf-8')) if not self.comercial and cover_path.is_file() else {}
        groups = defaultdict(list)
        broad_groups = defaultdict(list)
        self.exactas = defaultdict(set)
        self.artistas_sugeridos = {}
        self.canciones_sugeridas = []
        self.max_palabras_artista = 0
        documents = []
        titles = []
        credits = []
        for i, row in enumerate(self.rows):
            groups[row.get('categoria') or row['genero']].append(i)
            broad_groups[row['genero']].append(i)
            title = row['titulo']
            summary = titulo_base(title)
            artist_key = clave_exacta(row['artista'])
            aliases = ALIAS_ARTISTAS.get(artist_key, ())
            if artist_key not in self.artistas_sugeridos:
                names = (row['artista'], *aliases)
                keys = tuple(map(clave_exacta, names))
                name_words = tuple(map(palabras, names))
                self.artistas_sugeridos[artist_key] = i, keys, name_words
                self.max_palabras_artista = max(self.max_palabras_artista, *map(len, name_words))
            _, artist_keys, _ = self.artistas_sugeridos[artist_key]
            title_key = clave_exacta(title)
            variants = {title_key, clave_exacta(summary)}
            terms = tuple(part for variant in variants for name in artist_keys
                          for part in (variant + name, name + variant))
            title_words = palabras(summary)
            self.canciones_sugeridas.append((title_key, artist_key, terms, title_words))
            titles.append(' '.join(title_words))
            credits.append(' '.join((titles[-1], ' '.join(palabras(row['artista'])))))
            if self.comercial:
                artists = (row['artista'], row.get('artista_acreditado', ''), *aliases)
                for variant in {title, summary}:
                    self.exactas[clave_exacta(variant)].add(i)
                    for artist in artists:
                        if artist:
                            self.exactas[clave_exacta(f'{variant} {artist}')].add(i)
                            self.exactas[clave_exacta(f'{artist} {variant}')].add(i)
                documents.append(' '.join((summary, summary, title, row['artista'], row['artista'], *artists[1:],
                                           row['album'], row['categoria'], row['subgenero'], row['genero'])))
            else:
                documents.append(row['letra'])
        self.labels = sorted(groups)
        self.by_genre = {label: np.array(items) for label, items in (broad_groups | groups).items()}
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), strip_accents='unicode', max_features=90000, sublinear_tf=True)
        if self.comercial:
            self.vectorizer.set_params(token_pattern=r'(?u)\b\w+\b')
        self.vectors = self.vectorizer.fit_transform(documents)
        self.vectorizer_letras = None
        self.letras_normalizadas = {
            i: f' {words} ' for i, row in enumerate(self.rows)
            if self.comercial and row['letra'] and (words := ' '.join(palabras(row['letra'])))
        }
        if self.letras_normalizadas:
            self.vectorizer_letras = TfidfVectorizer(
                ngram_range=(1, 2), strip_accents='unicode', token_pattern=r'(?u)[^\W_]+',
                max_features=90000, sublinear_tf=True, dtype=np.float32,
            )
            self.indices_letras = np.array(list(self.letras_normalizadas), dtype=int)
            self.vectores_letras = self.vectorizer_letras.fit_transform(self.letras_normalizadas.values())
            self.letras_con_vector = np.zeros(len(self.rows), dtype=bool)
            self.letras_con_vector[self.indices_letras] = self.vectores_letras.getnnz(axis=1) > 0
        # Cada representación se normaliza a norma L2. Su producto punto es el coseno.
        self.vectorizer_caracteres = TfidfVectorizer(
            analyzer='char', ngram_range=(2, 5), sublinear_tf=True, dtype=np.float32,
        )
        nombres = [' '.join(parts[0]) for _, _, parts in self.artistas_sugeridos.values()]
        self.vectores_caracteres = self.vectorizer_caracteres.fit_transform(chain(titles, credits, nombres))
        orden_artista = {key: index for index, key in enumerate(self.artistas_sugeridos)}
        self.artista_por_cancion = np.array([orden_artista[artist] for _, artist, _, _ in self.canciones_sugeridas])
        self.index = np.arange(len(self.rows))
        self.aliases = {normalizar(label): label for label in self.by_genre}
        self.aliases.update({'hip hop': 'Hip-hop', 'rnb': 'R&B', 'musica latina': 'Latina', 'reggaeton': 'Reguetón'})
        self.fitted = joblib.load(model_path)
        self.predictor = None
        if 'version_avanzado' in self.fitted:
            from modelo_avanzado import cargar_predictor
            self.predictor = cargar_predictor(self.fitted)
        elif 'version_discogs' in self.fitted:
            from modelo_transferencia import cargar_predictor
            self.predictor = cargar_predictor(self.fitted)
        elif self.fitted.get('version_rasgos') == VERSION_RASGOS:
            self.model = self.fitted['modelo']
        else:
            raise ValueError('El modelo es incompatible con la versión de rasgos.')

    def track(self, index, consulta='', *, similitud=None):
        row = self.rows[index]
        cover = self.covers.get(row['id'], {})
        original = row.get('url_portada', '') if self.comercial else cover.get('url', '')
        has_cover = original.startswith('https://') and (self.comercial or cover.get('tipo') == 'original')
        track = {
            'id': row['id'], 'titulo': row['titulo'], 'artista': row['artista'],
            'genero': row.get('categoria') or row['genero'], 'genero_modelo': row['genero'],
            'album': row.get('album', ''), 'subgenero': row.get('subgenero', ''),
            'fragmento': fragmento(row['letra'], consulta), 'url_letra_oficial': row.get('url_letra_oficial', ''),
            'fuente_letra': row['fuente_letra'], 'url_reproducir': row['url_reproducir'],
            'tipo_letra': row.get('tipo_letra', ''),
            'imagen_url': original if has_cover else '/portada?id=' + quote(row['id'], safe=''),
            'imagen_tipo': 'original' if has_cover else 'generada',
            'licencia_audio': row['licencia_audio'], 'tipo_reproduccion': row.get('tipo_reproduccion', 'embed'),
            'url_cancion': row.get('url_cancion') or row['url_jamendo'],
        }
        if similitud is not None:
            track['similitud'] = float(max(0, min(1, similitud)))
        return track

    def indice_para_llm(self):
        if self.indice_llm is None:
            raise EmbeddingsNoDisponibles('El índice de embeddings no está disponible para este catálogo.')
        return self.indice_llm

    def resultados(self, ids, candidatos, consulta='', puntajes=None, metodo='coseno'):
        excluded = set(ids)
        rows = []
        if self.comercial:
            candidatos = self.index
        vectors = self.indice_para_llm().vectores if metodo == 'llm' else self.vectors
        available_vectors = vectors if candidatos is self.index else vectors[candidatos]
        similarity = available_vectors @ vectors[ids].T
        if metodo == 'coseno':
            similarity = similarity.toarray()
        for rank, index in enumerate(ids):
            song = self.track(index, consulta, similitud=puntajes[rank] if puntajes is not None else None)
            scores = similarity[:, rank]
            order = np.argsort(-scores, kind='stable')
            neighbors = islice((pos for pos in order if candidatos[pos] not in excluded), 3)
            song['recomendaciones'] = [self.track(candidatos[pos], similitud=scores[pos]) for pos in neighbors]
            rows.append(song)
        return rows

    def inicio(self):
        selections = [self.by_genre[label][0] for label in self.labels[:10]]
        indexed_lyrics = len(self.letras_normalizadas) if self.comercial else len(self.rows)
        return {'canciones': self.resultados(selections, self.index), 'total': len(self.rows), 'generos': self.labels,
                'tipo_catalogo': 'comercial' if self.comercial else 'letras',
                'con_letra': indexed_lyrics - self.con_fragmento,
                'con_fragmento': self.con_fragmento,
                'busqueda_llm': self.indice_llm is not None}

    def pagina(self, page):
        total = len(self.rows)
        pages = (total + POR_PAGINA - 1) // POR_PAGINA
        page = min(max(1, page), pages)
        start = (page - 1) * POR_PAGINA
        stop = min(total, start + POR_PAGINA)
        return {'canciones': [self.track(i) for i in range(start, stop)],
                'total': total, 'pagina': page, 'paginas': pages}

    def cancion(self, track_id):
        index = self.by_id.get(track_id)
        if index is None:
            return None
        row = self.rows[index]
        return {**self.track(index), 'letra': row['letra'], 'licencia_letra': row.get('licencia_letra', '')}

    def recomendaciones(self, track_id, exclude, metodo='coseno'):
        index = self.by_id.get(track_id)
        if index is None:
            return None
        blocked = {self.by_id[key] for key in exclude if key in self.by_id}
        blocked.add(index)
        vectors = self.indice_para_llm().vectores if metodo == 'llm' else self.vectors
        similarity = vectors @ vectors[index].T
        scores = similarity.ravel() if metodo == 'llm' else similarity.toarray().ravel()
        order = np.argsort(-scores, kind='stable')
        candidates = islice((i for i in order if i not in blocked), 3)
        return [self.track(i, similitud=scores[i]) for i in candidates]

    def portada(self, track_id):
        index = self.by_id.get(track_id)
        if index is None:
            return None
        track = self.rows[index]
        initial = escape((track['artista'].strip() or '?')[0].upper())
        shade, tone = blake2s(track_id.encode('utf-8'), digest_size=2).digest()
        hue = shade * 360 // 256
        accent = (hue + 27 + tone % 30) % 360
        ink = f'hsl({hue},47%,24%)'
        detail = f'hsl({accent},79%,65%)'
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
            f'<rect width="128" height="128" fill="{ink}"/>'
            f'<circle cx="64" cy="64" r="48" fill="none" stroke="{detail}" stroke-width="1.5"/>'
            f'<circle cx="64" cy="64" r="42" fill="none" stroke="{detail}" stroke-opacity=".6"/>'
            f'<circle cx="64" cy="64" r="36" fill="none" stroke="{detail}" stroke-opacity=".35"/>'
            f'<text x="64" y="80" text-anchor="middle" font-family="sans-serif" font-size="47" '
            f'font-weight="700" fill="#fff">{initial}</text></svg>'
        )
        return svg.encode('utf-8')

    def aproximaciones(self, query, subset=None):
        words = palabras(query)
        significant = tuple(word for word in words if len(word) >= 3)
        if not significant or sum(map(len, words)) < 4:
            return None, [], []
        text = ' '.join(words)
        vectorizer = self.vectorizer_caracteres
        fragments = vectorizer.build_analyzer()(text)
        # Una consulta con muy pocos fragmentos registrados carece de evidencia suficiente.
        if 2 * sum(fragment in vectorizer.vocabulary_ for fragment in fragments) < len(fragments):
            return None, [], []
        vector = vectorizer.transform([text])
        size = len(self.rows)
        titles, credits, artists = np.split((self.vectores_caracteres @ vector.T).toarray().ravel(), (size, 2 * size))
        scores = np.maximum.reduce((titles, credits, artists[self.artista_por_cancion]))
        nearby_artists = []
        for score, (index, _, names) in zip(artists, self.artistas_sugeridos.values()):
            if score >= .24 and any(coinciden_palabras_aproximadas(significant, name) for name in names):
                nearby_artists.append((float(score), index))
        nearby_songs = []
        universe = self.index if subset is None else subset
        ranked = universe[np.argsort(-scores[universe], kind='stable')[:120]]
        for index in ranked:
            if scores[index] < .20 or len(nearby_songs) == 6:
                break
            _, artist, _, title_words = self.canciones_sugeridas[index]
            _, _, names = self.artistas_sugeridos[artist]
            if any(coinciden_palabras_aproximadas(significant, (*title_words, *name)) for name in names):
                nearby_songs.append((float(scores[index]), index))
        nearby_artists.sort(key=lambda candidate: -candidate[0])
        return scores, nearby_artists[:3], nearby_songs

    def sugerencias_aproximadas(self, query):
        _, artists, songs = self.aproximaciones(query)
        matches = []
        for score, index in artists:
            track = self.track(index)
            name = track['artista']
            matches.append({'tipo': 'artista', 'texto': name, 'consulta': name, 'detalle': 'Artista',
                            'imagen_url': track['imagen_url'], 'similitud': min(1, score)})
        for score, index in songs:
            track = self.track(index)
            title, artist = track['titulo'], track['artista']
            matches.append({'tipo': 'cancion', 'texto': title, 'consulta': f'{title} {artist}',
                            'detalle': f'Canción · {artist}', 'artista': artist, 'imagen_url': track['imagen_url'],
                            'id': track['id'], 'similitud': min(1, score)})
        return matches

    def sugerencias(self, q):
        query = clave_exacta(q)
        if len(query) < 2:
            return []
        matched_artists = {}
        mixed_queries = {}
        words = palabras(q)
        splits = []
        for size in range(1, min(len(words) - 1, self.max_palabras_artista) + 1):
            for name, title, artist_first in ((words[:size], words[size:], True), (words[-size:], words[:-size], False)):
                keyword = ''.join(name)
                if len(keyword) >= 2:
                    splits.append((keyword, name, title, artist_first))
        for artist_key, (index, keys, names) in self.artistas_sugeridos.items():
            positions = [key.find(query) for key in keys]
            positions = [position for position in positions if position >= 0]
            if positions:
                matched_artists[artist_key] = (int(query not in keys), min(positions), index)
            elif splits:
                pairs = [(title, artist_first) for keyword, name, title, artist_first in splits
                         if any(key.startswith(keyword) for key in keys)
                         or any(coinciden_prefijos(name, parts) for parts in names)]
                if pairs:
                    mixed_queries[artist_key] = pairs

        def candidate_songs():
            for index, (title, artist, terms, title_words) in enumerate(self.canciones_sugeridas):
                artist_first = artist in matched_artists or query.startswith(artist)
                if title == query or query in terms:
                    yield 0, index, artist_first
                elif title.startswith(query) or any(term.startswith(query) for term in terms):
                    yield 1, index, artist_first
                elif artist in mixed_queries:
                    for parts, use_artist_first in mixed_queries[artist]:
                        if any(coinciden_prefijos(parts, title_words[start:])
                               for start in range(len(title_words) - len(parts) + 1)):
                            yield 2, index, use_artist_first
                            break
                elif artist in matched_artists:
                    yield 3, index, True
                elif len(query) >= 3 and query in title:
                    yield 4, index, False

        artists = []
        for _, _, index in nsmallest(3, matched_artists.values()):
            track = self.track(index)
            name = track['artista']
            artists.append({'tipo': 'artista', 'texto': name, 'consulta': name,
                            'detalle': 'Artista', 'imagen_url': track['imagen_url']})

        candidates = nsmallest(6, candidate_songs())
        typed_genre = re.sub(r'^(?:solo|solamente)\s+', '', normalizar(q))
        if typed_genre not in self.aliases and not artists and (not candidates or candidates[0][0] == 4):
            approximate = self.sugerencias_aproximadas(q)
            if approximate:
                return approximate

        songs = []
        completions = [artist['consulta'] for artist in artists]
        for _, index, artist_first in candidates:
            track = self.track(index)
            title, artist = track['titulo'], track['artista']
            full_query = f'{artist} {title}' if artist_first else f'{title} {artist}'
            songs.append({'tipo': 'cancion', 'texto': title, 'consulta': full_query,
                          'detalle': f'Canción · {artist}', 'artista': artist,
                          'imagen_url': track['imagen_url'], 'id': track['id']})
            if clave_exacta(title) != clave_exacta(artist):
                completions.append(full_query)

        completions = list(dict.fromkeys(completions))[:3]
        return [{'tipo': 'busqueda', 'texto': option, 'consulta': option} for option in completions] + artists + songs

    def puntajes_letras(self, query, subset):
        if self.vectorizer_letras is None:
            return None, None
        terms = self.vectorizer_letras.build_analyzer()(query)
        vocabulary = self.vectorizer_letras.vocabulary_
        words = [term for term in terms if ' ' not in term]
        if len(words) < 2:
            return None, None
        phrase = f" {' '.join(words)} "
        positions = [i for i, track in enumerate(subset) if phrase in self.letras_normalizadas.get(track, '')]
        if not positions and (2 * sum(word in vocabulary for word in words) < len(words)
                or not any(' ' in term and term in vocabulary for term in terms)):
            return None, None
        vector = self.vectorizer_letras.transform([query])
        scores = np.zeros(len(self.rows), dtype=np.float32)
        scores[self.indices_letras] = (self.vectores_letras @ vector.T).toarray().ravel()
        scores = scores[subset]
        if not positions:
            return scores, None
        matches = np.zeros(scores.shape, dtype=bool)
        matches[positions] = True
        # Añade un rasgo de peso 2 al vector de consulta y a las letras que contienen la frase.
        # Conserva la detección literal aunque algún término haya quedado fuera del vocabulario TF-IDF.
        norma_consulta = np.sqrt(4 + bool(vector.nnz))
        normas_letras = np.sqrt(4 + self.letras_con_vector[subset[matches]])
        cosenos = scores / norma_consulta
        cosenos[matches] = (scores[matches] + 4) / (norma_consulta * normas_letras)
        return cosenos, matches

    def coincidencia_voz(self, query, subset):
        text = ' '.join(palabras(query))
        if len(text.replace(' ', '')) < 5:
            return None
        size = len(self.rows)
        vector = self.vectorizer_caracteres.transform([text])
        titles, credits = np.split((self.vectores_caracteres[:2 * size] @ vector.T).toarray().ravel(), 2)
        candidates = set(subset[np.argsort(-titles[subset], kind='stable')[:24]])
        candidates.update(subset[np.argsort(-credits[subset], kind='stable')[:24]])

        matches = {}
        for index in candidates:
            _, artist, _, title_words = self.canciones_sugeridas[index]
            title = ' '.join(title_words)
            _, _, names = self.artistas_sugeridos[artist]
            variants = [title]
            for name in map(' '.join, names):
                variants.extend((f'{title} {name}', f'{name} {title}', f'{title} de {name}', f'{title} by {name}'))
            score = max(SequenceMatcher(None, text, variant).ratio() for variant in variants)
            key = (artist, title)
            match = (score, normalizar(self.rows[index]['titulo']) == title, -index)
            if key not in matches or match > matches[key]:
                matches[key] = match
        best = sorted(matches.values(), reverse=True)[:2]
        if not best or best[0][0] < .82 or (len(best) > 1 and best[0][0] - best[1][0] < .025):
            return None
        return -best[0][2]

    def letra_aproximada_voz(self, query, subset, scores):
        words = palabras(query)
        size = len(words)
        if scores is None or size < 5:
            return None
        middle = size // 2
        anchors = (f" {' '.join(words[:middle])} ", f" {' '.join(words[middle:])} ")
        matches = np.zeros(len(subset), dtype=bool)
        for pos in np.argsort(-scores, kind='stable')[:96]:
            if scores[pos] <= 0:
                break
            lyrics = self.letras_normalizadas.get(subset[pos], '')
            if not any(anchor in lyrics for anchor in anchors):
                continue
            tokens = lyrics.split()
            matches[pos] = any(
                sum(a == b for a, b in zip(words, tokens[start:start + size])) >= size - 1
                for start in range(len(tokens) - size + 1)
            )
        return matches if matches.any() else None

    def consulta_voz(self, transcription):
        text = ' '.join(transcription.split())
        if len(text) <= 250:
            return text
        if self.vectorizer_letras is not None:
            vectorizer, vectors, indices = self.vectorizer_letras, self.vectores_letras, self.indices_letras
        elif not self.comercial:
            vectorizer, vectors, indices = self.vectorizer, self.vectors, self.index
        else:
            return acortar_consulta(text)

        scores = (vectors @ vectorizer.transform([text]).T).toarray().ravel()
        words = palabras(text)
        matcher = SequenceMatcher(None, autojunk=False)
        matcher.set_seq2(words)
        best = (0, 0., 0)
        for position in np.argsort(-scores, kind='stable')[:16]:
            if scores[position] <= 0:
                break
            matcher.set_seq1(palabras(self.rows[indices[position]]['letra']))
            match = matcher.find_longest_match()
            best = max(best, (match.size, scores[position], match.b))
        size, _, start = best
        if size >= 5:
            return acortar_consulta(' '.join(words[start:start + size]))
        if size:
            start = max(0, start - 4)
            return acortar_consulta(' '.join(words[start:start + 16]))
        return acortar_consulta(text)

    def buscar(self, q, genero='', track_id='', metodo='coseno', *, voz=False):
        query = normalizar(q)
        if voz and not self.exactas.get(clave_exacta(query)):
            spoken = ' '.join(palabras(q))
            cleaned = COMANDO_VOZ.sub('', spoken)
            if cleaned and cleaned != spoken:
                q = query = cleaned
        typed_genre = re.sub(r'^(?:solo|solamente)\s+', '', query)
        selected = genero if genero in self.by_genre else None
        requested_index = self.by_id.get(track_id)
        if requested_index is None and not selected and (genre := self.aliases.get(typed_genre)) in self.by_genre:
            selected, query = genre, ''
        subset = self.by_genre[selected] if selected else self.index
        genre_only = not query and selected and self.comercial
        if genre_only:
            query = normalizar(selected)
        elif not query:
            return {'canciones': self.resultados(subset[:10], subset, metodo=metodo), 'destacado': None}
        choices = () if genre_only else self.exactas.get(clave_exacta(query), ())
        if selected:
            choices = set(choices).intersection(subset)
        exact = next(iter(choices)) if len(choices) == 1 else None
        if requested_index is not None and (not selected or requested_index in subset):
            exact = requested_index
        search_lyrics = not choices and exact is None and not genre_only
        lyric_scores, literal_lyrics = self.puntajes_letras(query, subset) if search_lyrics else (None, None)
        voice_priority = None
        if voz and search_lyrics and literal_lyrics is None:
            match = self.coincidencia_voz(query, subset)
            voice_priority = subset == match if match is not None else self.letra_aproximada_voz(query, subset, lyric_scores)
        if metodo == 'llm':
            scores = self.indice_para_llm().puntuaciones(q if not genre_only else query)[subset]
            priority = literal_lyrics if literal_lyrics is not None else voice_priority
            response = self.respuesta_busqueda(query, subset, scores, exact, metodo=metodo, prioridad=priority)
            response['metodo'] = 'llm'
            return response
        vector = self.vectorizer.transform([query])
        available_vectors = self.vectors if subset is self.index else self.vectors[subset]
        scores = (available_vectors @ vector.T).toarray().ravel()
        approximate = False
        if search_lyrics:
            if literal_lyrics is not None:
                scores = lyric_scores
            elif lyric_scores is not None and np.any(lyric_scores > 0):
                scores = np.maximum(scores, lyric_scores)
            elif voice_priority is None and (not vector.nnz or any(
                    len(word) >= 3 and word not in self.vectorizer.vocabulary_ for word in palabras(query))):
                char_scores, _, nearby = self.aproximaciones(query, subset)
                if nearby:
                    scores = char_scores[subset]
                    approximate = True
        if not np.any(scores > 0) and exact is not None:
            row = self.rows[exact]
            vector = self.vectorizer.transform([f"{row['titulo']} {row['artista']}"])
            scores = (available_vectors @ vector.T).toarray().ravel()
            if requested_index is not None and not np.any(scores > 0):
                scores = (available_vectors @ self.vectors[exact].T).toarray().ravel()
        response = self.respuesta_busqueda(query, subset, scores, exact,
                                           solo_positivos=approximate or literal_lyrics is not None,
                                           prioridad=voice_priority)
        if approximate and response['canciones']:
            response['aproximada'] = True
        return response

    def respuesta_busqueda(self, query, subset, scores, exact, metodo='coseno', solo_positivos=False, prioridad=None):
        if prioridad is None and not np.any(scores > 0):
            return {'canciones': [], 'destacado': None}
        order = np.lexsort((-scores, ~prioridad)) if prioridad is not None else np.argsort(-scores, kind='stable')
        ranking = order[:10]
        if solo_positivos:
            ranking = ranking[scores[ranking] > 0]
        results = self.resultados(subset[ranking], subset, query, scores[ranking], metodo=metodo)
        featured = None
        if exact is not None:
            featured = self.track(exact)
            result_ids = [row['id'] for row in results]
            featured['recomendaciones'] = self.recomendaciones(featured['id'], result_ids, metodo=metodo)
        return {'canciones': results, 'destacado': featured}

    def genero(self, contenido):
        if self.predictor:
            return self.predictor(io.BytesIO(contenido))
        with threadpool_limits(limits=1):
            features = extraer_rasgos(io.BytesIO(contenido))[None, :]
            first = str(self.model.predict(features)[0])
            scores = self.model.predict_proba(features)[0]
        other = [str(self.model.classes_[i]) for i in np.argsort(-scores) if self.model.classes_[i] != first]
        return resultado_genero([first, *other[:2]], self.model.classes_, scores)


class Solicitud(BaseHTTPRequestHandler):
    def __init__(self, *args, catalogo, **kwargs):
        self.catalogo = catalogo
        super().__init__(*args, **kwargs)

    def enviar(self, status, data, content_type='application/json; charset=utf-8', cache=None, *, attachment=None):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        if cache:
            self.send_header('Cache-Control', cache)
        if attachment:
            filename = re.sub(r'[^a-zA-Z0-9._-]', '_', attachment)
            encoded = quote(attachment, safe='')
            self.send_header('Content-Disposition', f"attachment; filename=\"{filename}\"; filename*=UTF-8''{encoded}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        target = urlsplit(self.path)
        params = parse_qs(target.query)
        metodo = params.get('metodo', ['coseno'])[0]
        if target.path in ('/api/buscar', '/api/recomendaciones') and metodo not in METODOS_BUSQUEDA:
            self.enviar(400, {'error': 'Selecciona un método de búsqueda válido.'})
            return
        if target.path == '/healthz':
            self.enviar(200, {'estado': 'ok'})
        elif target.path == '/':
            self.enviar(200, (HERE / 'web' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        elif target.path == '/style.css':
            self.enviar(200, (HERE / 'web' / 'style.css').read_bytes(), 'text/css; charset=utf-8', cache='no-cache')
        elif target.path == '/' + SWEETALERT_JS:
            self.enviar(200, (HERE / 'web' / 'vendor' / SWEETALERT_JS).read_bytes(),
                        'application/javascript; charset=utf-8', cache='public, max-age=31536000, immutable')
        elif target.path == '/studio.webp':
            self.enviar(200, (HERE / 'web' / 'studio.webp').read_bytes(), 'image/webp', cache='no-cache')
        elif target.path == '/catalogo.csv':
            self.enviar(200, self.catalogo.contenido_csv, 'text/csv; charset=utf-8',
                        cache='no-store', attachment=self.catalogo.nombre_csv)
        elif target.path == '/api/inicio':
            self.enviar(200, self.catalogo.inicio())
        elif target.path == '/api/catalogo':
            try:
                page = int(params.get('pagina', ['1'])[0])
            except ValueError:
                self.enviar(400, {'error': 'Indica un número de página.'})
                return
            self.enviar(200, self.catalogo.pagina(page))
        elif target.path == '/api/cancion':
            track = self.catalogo.cancion(params.get('id', [''])[0])
            self.enviar(200, track) if track else self.enviar(404, {'error': 'La canción no existe.'})
        elif target.path == '/api/recomendaciones':
            track_id = params.get('id', [''])[0]
            exclude = params.get('excluir', [''])[0].split(',')
            if len(exclude) > 10 or any(len(item) > 40 for item in exclude):
                self.enviar(400, {'error': 'Envía hasta diez IDs de resultados.'})
                return
            try:
                recommendations = self.catalogo.recomendaciones(track_id, exclude, metodo=metodo)
            except EmbeddingsNoDisponibles:
                self.enviar(503, {'error': 'Las recomendaciones por embeddings no están disponibles.'})
                return
            if recommendations is None:
                self.enviar(404, {'error': 'La canción no existe.'})
            else:
                self.enviar(200, {'canciones': recommendations})
        elif target.path == '/portada':
            cover = self.catalogo.portada(params.get('id', [''])[0])
            if cover is not None:
                self.enviar(200, cover, 'image/svg+xml; charset=utf-8', cache='public, max-age=86400')
            else:
                self.enviar(404, {'error': 'La canción no existe.'})
        elif target.path in ('/api/buscar', '/api/sugerencias'):
            query = params.get('q', [''])[0]
            if len(query) > 250:
                self.enviar(400, {'error': 'Usa hasta 250 caracteres para la búsqueda.'})
                return
            if target.path == '/api/sugerencias':
                self.enviar(200, {'sugerencias': self.catalogo.sugerencias(query)})
            else:
                genre = params.get('genero', [''])[0]
                track_id = params.get('id', [''])[0]
                try:
                    result = self.catalogo.buscar(query, genre, track_id, metodo=metodo, voz=params.get('origen') == ['voz'])
                except EmbeddingsNoDisponibles:
                    self.enviar(503, {'error': 'La búsqueda con embeddings no está disponible. Puedes usar TF-IDF.'})
                    return
                self.enviar(200, result)
        elif target.path == '/favicon.ico':
            self.enviar(204, b'', 'image/x-icon')
        else:
            self.enviar(404, {'error': 'Esta dirección no existe.'})

    def do_POST(self):
        target = urlsplit(self.path)
        endpoint = target.path
        if endpoint not in ('/api/genero', '/api/voz'):
            self.enviar(404, {'error': 'Esta dirección no existe.'})
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            size = 0
        voice = endpoint == '/api/voz'
        limit = MAX_VOZ_BYTES if voice else MAX_AUDIO_BYTES
        if not 0 < size <= limit:
            self.enviar(413, {'error': f'Sube un MP3 o WAV de hasta {limit // (1024 * 1024)} MB.'})
            return
        if voice:
            idioma = parse_qs(target.query).get('idioma', ['auto'])[0]
            if idioma not in IDIOMAS:
                self.enviar(400, {'error': 'Selecciona un idioma de reconocimiento válido.'})
                return
            try:
                self.connection.settimeout(30)
                transcription = transcribir_subida(self.rfile, size, idioma)
            except ReconocimientoOcupado as error:
                self.enviar(503, {'error': str(error)})
                return
            except TimeoutError:
                self.enviar(408, {'error': 'La subida tardó demasiado. Intenta otra vez.'})
                return
            except (ImportError, RuntimeError):
                self.enviar(503, {'error': 'El reconocimiento de voz no está disponible.'})
                return
            except ValueError as error:
                self.enviar(422, {'error': str(error)})
                return
            except OSError:
                self.enviar(422, {'error': 'No pudimos leer el archivo de audio.'})
                return
            consulta = self.catalogo.consulta_voz(transcription)
            self.enviar(200, {'transcripcion': transcription, 'consulta': consulta})
            return
        try:
            result = self.catalogo.genero(self.rfile.read(size))
        except (OSError, RuntimeError, ValueError):
            self.enviar(422, {'error': 'Elige un MP3 o WAV con al menos dos segundos de música audible.'})
            return
        self.enviar(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    catalogo_default = CATALOGO_CONOCIDO if CATALOGO_CONOCIDO.is_file() else HERE / 'upspotify_con_letras.csv'
    parser.add_argument('--catalogo', type=Path, default=catalogo_default)
    advanced = HERE / 'genero_avanzado.joblib'
    parser.add_argument('--modelo', type=Path, default=advanced if advanced.is_file() else HERE / 'genero_transferencia.joblib')
    parser.add_argument('--portadas', type=Path, default=HERE / 'portadas.json')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--puerto', type=int, default=os.environ.get('PORT', 8765))
    parser.add_argument('--certificado', type=Path, help='Certificado TLS en formato PEM')
    parser.add_argument('--clave', type=Path, help='Clave privada TLS en formato PEM')
    args = parser.parse_args()
    if (args.certificado is None) != (args.clave is None):
        parser.error('Indica --certificado y --clave para activar HTTPS.')
    tls = None
    if args.certificado:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.load_cert_chain(args.certificado, args.clave)
    catalogo = Catalogo(args.catalogo, args.modelo, args.portadas)
    with ThreadingHTTPServer((args.host, args.puerto), partial(Solicitud, catalogo=catalogo)) as server:
        if tls:
            server.socket = tls.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
        scheme = 'https' if tls else 'http'
        print(f'UPSpotify en {scheme}://{args.host}:{args.puerto} ({len(catalogo.rows)} canciones)', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
