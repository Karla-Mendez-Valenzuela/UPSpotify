"""Extrae letras de páginas autorizadas y guarda una copia del catálogo de UPSpotify."""

import argparse
import csv
import json
import multiprocessing
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

from lxml import etree, html

from importar_letras import CAMPOS_LETRA, CATALOGO, guardar_csv, leer_csv


AGENTE = 'UPSpotifyLyricImport'
ESTADOS = ('texto autorizado', 'fragmento autorizado')
CAMPOS_EXTRACCION = ('url', 'selector_xpath', 'licencia_letra', 'estado_letra', 'fragmento')
CAMPOS_FUENTES = ('id_apple', *CAMPOS_EXTRACCION)
CAMPOS_INDICE = ('titulo', 'artista', *CAMPOS_EXTRACCION)
CAMPOS_BUSCADOR = ('url', 'parametro_titulo', 'parametro_artista', 'resultados_xpath', 'titulo_xpath',
                  'artista_xpath', 'enlace_xpath', 'letra_xpath', 'licencia_xpath')
INDICE_INCLUIDO = Path(__file__).with_name('indice_fuentes_letras.csv')
DOMINIOS_INCLUIDOS = {
    'es.wikisource.org', 'hymnary.org', 'www.hymnary.org',
    'raw.githubusercontent.com', 'rpo.library.utoronto.ca', 'scholarsjunction.msstate.edu',
}
COLECCION_HYMNARY = (
    'https://raw.githubusercontent.com/OpenChristianData/open-christian-data/'
    'a09bef70799ca6bea6199e48fa4bd14c1d723a06/data/hymns/hymnary-pd/collection.json'
)
DOMINIOS_RESTRINGIDOS = ('letras.com', 'letras.mus.br', 'ouvirmusica.com.br')
LIMITE_BYTES = 2 * 1024 * 1024


class Redirecciones(HTTPRedirectHandler):
    def __init__(self, comprobar):
        self.comprobar = comprobar

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.comprobar(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class FuentesWeb:
    def __init__(self, dominios, ultimas_solicitudes=None, candados=None):
        self.dominios = set(dominios)
        self.ultima_solicitud = {} if ultimas_solicitudes is None else ultimas_solicitudes
        self.candados = {} if candados is None else candados
        self.para_robots = build_opener(Redirecciones(self.dominio))
        self.para_paginas = build_opener(Redirecciones(self.comprobar_robots))

    def dominio(self, url):
        parsed = urlsplit(url)
        host = parsed.hostname
        if parsed.scheme != 'https' or not host or parsed.username is not None or parsed.port not in (None, 443):
            raise ValueError('Usa una URL HTTPS sin credenciales y con el puerto estándar.')
        if any(host == blocked or host.endswith('.' + blocked) for blocked in DOMINIOS_RESTRINGIDOS):
            raise ValueError(f'{host} restringe la extracción automatizada.')
        if host not in self.dominios:
            raise ValueError(f'{host} carece de autorización en --dominio.')
        return host

    @lru_cache(maxsize=32)
    def reglas_robots(self, host):
        url = f'https://{host}/robots.txt'
        rules = RobotFileParser(url)
        try:
            data, _, _ = self.descargar(self.para_robots, url)
        except HTTPError as exc:
            if exc.code not in (404, 410):
                raise
            data = b''
        rules.parse(data.decode('utf-8-sig', errors='replace').splitlines())
        return rules

    def comprobar_robots(self, url):
        host = self.dominio(url)
        rules = self.reglas_robots(host)
        if not rules.can_fetch(AGENTE, url):
            raise ValueError(f'robots.txt impide consultar la ruta en {host}.')
        # Una redirección también reserva su turno en el dominio de destino.
        with self.candados.get(host, nullcontext()):
            last = self.ultima_solicitud.get(host)
            if last is not None:
                delay = max(1, rules.crawl_delay(AGENTE) or 0)
                sleep(max(0, last + delay - monotonic()))
            self.ultima_solicitud[host] = monotonic()

    def descargar(self, opener, url, limite=LIMITE_BYTES):
        request = Request(url, headers={'User-Agent': f'{AGENTE}/1.0'})
        with opener.open(request, timeout=15) as response:
            data = response.read(limite + 1)
            if len(data) > limite:
                raise ValueError(f'La respuesta supera {limite // (1024 * 1024)} MiB.')
            return data, response.headers, response.geturl()

    @lru_cache(maxsize=8)
    def pagina(self, url):
        self.comprobar_robots(url)
        data, headers, final_url = self.descargar(self.para_paginas, url)
        if headers.get_content_type() not in ('text/html', 'application/xhtml+xml'):
            raise ValueError('La fuente debe entregar una página HTML.')
        parser = html.HTMLParser(encoding=headers.get_content_charset())
        return html.fromstring(data, parser=parser), final_url

    @lru_cache(maxsize=1)
    def coleccion_hymnary(self):
        self.comprobar_robots(COLECCION_HYMNARY)
        data, _, _ = self.descargar(self.para_paginas, COLECCION_HYMNARY, 64 * 1024 * 1024)
        archive = json.loads(data)
        meta = archive.get('meta', {})
        if meta.get('id') != 'hymnary-pd' or meta.get('license') != 'public-domain':
            raise ValueError('No se pudo verificar la identificación de la colección histórica de Hymnary.')
        return {row['entry_id']: '\n\n'.join(row['stanzas']) for row in archive['data']}


def extraer(documento, selector, fragmento):
    nodes = documento.xpath(selector)
    if not isinstance(nodes, list) or len(nodes) != 1 or not isinstance(nodes[0], html.HtmlElement):
        raise ValueError('El selector XPath debe identificar un único elemento HTML.')
    element = deepcopy(nodes[0])
    for excluded in element.xpath('.//script | .//style | .//noscript | .//template'):
        excluded.drop_tree()
    for node in element.iterdescendants('br', 'p', 'div', 'li', 'blockquote', 'pre'):
        node.tail = '\n' + (node.tail or '')
    lines = [' '.join(line.split()) for line in element.text_content().splitlines()]
    text = re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()
    if not text or len(text) > 20_000:
        raise ValueError('El bloque de letra está vacío o supera 20.000 caracteres.')
    if fragmento:
        return recortar_fragmento(text, fragmento)
    return text


def normalizar(texto):
    decomposed = unicodedata.normalize('NFKD', texto.casefold())
    without_marks = ''.join(char for char in decomposed if not unicodedata.combining(char))
    return ' '.join(re.findall(r'[^\W_]+', without_marks))


def recortar_fragmento(texto, fragmento):
    words = list(re.finditer(r'[^\W_]+', texto))
    keys = [normalizar(word[0]) for word in words]
    wanted = normalizar(fragmento).split()
    if wanted:
        for start in range(len(words) - len(wanted) + 1):
            end = start + len(wanted)
            if keys[start:end] == wanted:
                return ' '.join(texto[words[start].start():words[end - 1].end()].split())
    raise ValueError('El fragmento indicado no se encontró en la fuente.')


def clave_grabacion(row):
    return normalizar(row['titulo']), normalizar(row['artista'])


def localizar_fuentes(rows, archivo):
    recordings = defaultdict(list)
    for track, row in rows.items():
        recordings[clave_grabacion(row)].append(track)

    sources = {}
    with archivo.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        missing = set(CAMPOS_INDICE) - set(columns)
        if missing or len(set(columns)) != len(columns):
            raise ValueError(f'{archivo.name}: revisa las columnas del índice de fuentes.')
        for source in reader:
            if None in source or any(value is None for value in source.values()):
                raise ValueError(f'{archivo.name}: fila mal formada en la línea {reader.line_num}.')
            key = clave_grabacion(source)
            if not all(key):
                raise ValueError(f'{archivo.name}: indica el título y artista en la línea {reader.line_num}.')
            candidates = recordings.get(key, ())
            album = normalizar(source.get('album', ''))
            if album:
                candidates = [track for track in candidates if normalizar(rows[track].get('album', '')) == album]
            if len(candidates) != 1:
                continue
            track = candidates[0]
            if track in sources:
                raise ValueError(f'{archivo.name}: hay más de una fuente para la pista {track}.')
            sources[track] = source
    return sources


def leer_buscador(archivo):
    with archivo.open(encoding='utf-8-sig') as source:
        config = json.load(source)
    if not isinstance(config, dict) or any(
        not isinstance(config.get(key), str) or not config[key].strip() for key in CAMPOS_BUSCADOR
    ):
        raise ValueError('Completa los campos de la configuración del buscador web.')
    if config['parametro_titulo'] == config['parametro_artista']:
        raise ValueError('La URL de búsqueda necesita parámetros distintos para título y artista.')
    if config.get('estado_letra', 'texto autorizado') not in ESTADOS:
        raise ValueError('Usa un estado de letra reconocido para el contenido del proveedor.')
    licenses = config.get('licencias')
    if not isinstance(licenses, dict) or not licenses or any(
        not normalizar(label) or not isinstance(credit, str) or not credit.strip()
        for label, credit in licenses.items()
    ):
        raise ValueError('Indica las licencias reutilizables que el sitio muestra y su crédito.')
    config['licencias'] = {normalizar(label): credit.strip() for label, credit in licenses.items()}
    for key in (*CAMPOS_BUSCADOR, 'album_xpath'):
        expression = config.get(key, '')
        if key.endswith('_xpath') and expression:
            try:
                etree.XPath(expression)
            except (TypeError, etree.LxmlError) as exc:
                raise ValueError(f'Selector XPath inválido en {key}.') from exc
    return config


def texto_xpath(node, expression):
    value = node.xpath(expression)
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else ''
    return value.text_content().strip() if isinstance(value, html.HtmlElement) else (
        value.strip() if isinstance(value, str) else ''
    )


def buscar_letra_web(web, config, row):
    title, artist = clave_grabacion(row)
    if not title or not artist:
        return None, 'sin coincidencia'
    base = urlsplit(config['url'])
    query = dict(parse_qsl(base.query, keep_blank_values=True))
    query[config['parametro_titulo']] = row['titulo']
    query[config['parametro_artista']] = row['artista']
    page, search_url = web.pagina(base._replace(query=urlencode(query), fragment='').geturl())
    nodes = page.xpath(config['resultados_xpath'])
    if not isinstance(nodes, list):
        raise ValueError('El selector de resultados debe devolver elementos HTML.')
    album = normalizar(row.get('album', ''))
    album_xpath = config.get('album_xpath')
    matches = set()
    for node in nodes:
        if not isinstance(node, html.HtmlElement):
            raise ValueError('El selector de resultados debe devolver elementos HTML.')
        if title != normalizar(texto_xpath(node, config['titulo_xpath'])) or (
            artist != normalizar(texto_xpath(node, config['artista_xpath']))
        ):
            continue
        if album and album_xpath and album != normalizar(texto_xpath(node, album_xpath)):
            continue
        link = texto_xpath(node, config['enlace_xpath'])
        if link:
            matches.add(urljoin(search_url, link))
    if len(matches) != 1:
        return None, 'ambiguas' if matches else 'sin coincidencia'
    lyrics, final_url = web.pagina(next(iter(matches)))
    credit = config['licencias'].get(normalizar(texto_xpath(lyrics, config['licencia_xpath'])))
    if not credit:
        return None, 'sin licencia reconocida'
    text = extraer(lyrics, config['letra_xpath'], '')
    values = dict(letra=text, fuente_letra=final_url, licencia_letra=credit,
                  estado_letra=config.get('estado_letra', 'texto autorizado'))
    return values, 'encontradas'


def procesar_busquedas(pendientes, dominios, config, ultimas_solicitudes=None, candados=None):
    web = FuentesWeb(dominios, ultimas_solicitudes, candados)
    results = []
    for position, (track, row) in enumerate(pendientes, 1):
        try:
            values, status = buscar_letra_web(web, config, row)
            results.append((track, values, status, None))
        except (OSError, ValueError, etree.LxmlError) as exc:
            results.append((track, None, 'errores de fuente', str(exc)))
        if position == 1 or position % 25 == 0 or position == len(pendientes):
            print(f'Lote iniciado en la pista {pendientes[0][0]}. Intentos de búsqueda {position}/{len(pendientes)}.',
                  flush=True)
    return results


def procesar_lote(pendientes, dominios, automatico, ultimas_solicitudes=None, candados=None):
    web = FuentesWeb(dominios, ultimas_solicitudes, candados)
    results = []
    for track, source in pendientes:
        state = source['estado_letra'].strip()
        fragment = source['fragmento'].strip()
        license_info = source['licencia_letra'].strip()
        selector = source['selector_xpath'].strip()
        hymn = source.get('entrada_hymnary', '').strip() if automatico else ''
        url = source['url'].strip()
        try:
            if state not in ESTADOS or bool(fragment) != (state == 'fragmento autorizado'):
                raise ValueError('Indica un estado válido y completa fragmento solo para letras parciales.')
            if not license_info or not (selector or hymn):
                raise ValueError('Indica la licencia y un selector XPath o una entrada histórica.')
            if hymn:
                if state != 'fragmento autorizado':
                    raise ValueError('La entrada histórica se usa para fragmentos verificados de una grabación.')
                web.dominio(url)
                original = web.coleccion_hymnary().get(hymn, '')
                lyric = recortar_fragmento(original, fragment)
                final_url = url
            else:
                document, final_url = web.pagina(url)
                lyric = extraer(document, selector, fragment)
        except (OSError, ValueError, etree.LxmlError) as exc:
            results.append((track, None, 'errores de fuente', str(exc)))
            continue
        values = dict(letra=lyric, fuente_letra=final_url, licencia_letra=license_info, estado_letra=state)
        results.append((track, values, 'encontradas', None))
    return results


def procesar_lotes(lotes, dominios, argumento, procesos, operacion):
    if len(lotes) < 2 or procesos == 1:
        for batch in lotes:
            yield from operacion(batch, dominios, argumento)
        return
    workers = min(procesos, len(lotes), 61) if sys.platform == 'win32' else min(procesos, len(lotes))
    print(f'Consultando fuentes con {workers} subprocesos.', flush=True)
    context = multiprocessing.get_context('spawn')
    with context.Manager() as manager, ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        last_requests = manager.dict()
        host_locks = {host: manager.Lock() for host in dominios}
        futures = [executor.submit(operacion, batch, dominios, argumento, last_requests, host_locks)
                   for batch in lotes]
        for future in as_completed(futures):
            yield from future.result()


def procesar_fuentes(pendientes, dominios, automatico, procesos):
    if procesos == 1:
        return procesar_lotes([pendientes], dominios, automatico, procesos, procesar_lote)
    groups = defaultdict(list)
    for track, source in pendientes:
        url = COLECCION_HYMNARY if automatico and source.get('entrada_hymnary', '').strip() else source['url'].strip()
        try:
            host = urlsplit(url).hostname
        except ValueError:
            host = None  # El lote informa la URL inválida como error de la ficha.
        groups[host].append((track, source))
    return procesar_lotes(list(groups.values()), dominios, automatico, procesos, procesar_lote)


def ampliar(catalogo, fuentes, salida, dominios, *, automatico=False, procesos=1, busqueda_web=False):
    if procesos < 1:
        raise ValueError('--procesos debe ser un entero mayor que cero.')
    if salida.resolve() in (catalogo.resolve(), fuentes.resolve()):
        raise ValueError('La salida debe ser un archivo distinto de las dos entradas.')
    required = ('id_apple', 'estado_letra', 'titulo', 'artista') if automatico or busqueda_web else ('id_apple', 'estado_letra')
    fields, rows = leer_csv(catalogo, required)
    if not rows:
        raise ValueError('El catálogo debe contener pistas.')
    if busqueda_web:
        config = leer_buscador(fuentes)
        FuentesWeb(dominios).dominio(config['url'])
        sources = rows
    elif automatico:
        sources = localizar_fuentes(rows, fuentes)
        print(f'Modo índice local. {len(rows)} pistas cruzadas por título y artista. {len(sources)} con fuente identificada.')
    else:
        _, sources = leer_csv(fuentes, CAMPOS_FUENTES)
        if not sources:
            raise ValueError('El listado de fuentes debe contener filas.')
        unknown = sources.keys() - rows.keys()
        if unknown:
            raise ValueError('IDs de fuente ausentes en el catálogo: ' + ', '.join(sorted(unknown)[:10]))

    pendientes = []
    for track, source in sources.items():
        current = rows[track]
        if current['estado_letra'] == 'instrumental' or (
            current.get('letra', '').strip() and current['estado_letra'] != 'fragmento autorizado'
        ):
            continue
        pendientes.append((track, source))

    if busqueda_web:
        print(f'Modo búsqueda web. {len(pendientes)} pistas por consultar por título y artista.', flush=True)
        batch_count = min(len(pendientes), procesos, 61)
        batches = [pendientes[i::batch_count] for i in range(batch_count)]
        results = procesar_lotes(batches, dominios, config, procesos, procesar_busquedas)
    else:
        results = procesar_fuentes(pendientes, dominios, automatico, procesos)

    updated = 0
    status_counts = Counter()
    for track, values, status, error in results:
        status_counts[status] += 1
        if error is not None:
            print(f'{track}: {error}', file=sys.stderr)
        if values is None:
            continue
        current = rows[track]
        if any(current.get(key) != value for key, value in values.items()):
            current.update(values)
            updated += 1
    missing_fields = [field for field in CAMPOS_LETRA if field not in fields]
    guardar_csv(salida, [*fields, *missing_fields], rows.values())
    coverage = Counter(row['estado_letra'] for row in rows.values() if row.get('letra', '').strip())
    complete = sum(coverage.values()) - coverage['fragmento autorizado']
    if busqueda_web:
        print(f"Búsqueda web. {status_counts['encontradas']} encontradas, {status_counts['sin coincidencia']} sin coincidencia, "
              f"{status_counts['ambiguas']} ambiguas y {status_counts['sin licencia reconocida']} sin licencia reconocida.")
    print(f'{salida}: {len(rows)} pistas, {complete} letras completas, '
          f"{coverage['fragmento autorizado']} fragmentos, {updated} actualizaciones y {status_counts['errores de fuente']} errores de fuente.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogo', type=Path, default=CATALOGO, help='CSV base de UPSpotify')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--fuentes', type=Path, help='CSV de URLs autorizadas, enlazadas por id_apple')
    selection.add_argument('--indice', type=Path, help='Índice alternativo con título y artista; por defecto se usa el incluido')
    selection.add_argument('--buscador', type=Path, help='Configuración JSON para buscar por título y artista en la web')
    parser.add_argument('--dominio', action='append', help='Dominio autorizado. Repite para añadir otros.')
    parser.add_argument('--procesos', type=int, default=4, help='Máximo de subprocesos simultáneos (por defecto: 4)')
    parser.add_argument('--salida', type=Path, required=True, help='Ruta del nuevo catálogo')
    args = parser.parse_args()
    if (args.fuentes or args.indice or args.buscador) and not args.dominio:
        parser.error('Indica --dominio para las páginas del listado personalizado.')
    domains = {host.strip().lower() for host in args.dominio} if args.dominio else DOMINIOS_INCLUIDOS
    try:
        ampliar(args.catalogo, args.buscador or args.fuentes or args.indice or INDICE_INCLUIDO, args.salida, domains,
                automatico=not (args.fuentes or args.buscador), procesos=args.procesos,
                busqueda_web=args.buscador is not None)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
