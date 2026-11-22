"""Consulta lyrics.ovh y rellena la columna letra en una copia del CSV."""

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from importar_letras import CATALOGO, guardar_csv, leer_csv


API = 'https://api.lyrics.ovh/v1'
INTERVALO = 0.25
TIMEOUT = 8
INTENTOS = 3
LIMITE = 1024 * 1024
REINTENTABLES = {429, 500, 502, 503, 504}
_candado = Lock()
_siguiente = 0.0


def esperar_turno():
    global _siguiente
    while True:
        with _candado:
            ahora = time.monotonic()
            demora = _siguiente - ahora
            if demora <= 0:
                _siguiente = ahora + INTERVALO
                return
        time.sleep(demora)


def aplazar(segundos):
    global _siguiente
    with _candado:
        _siguiente = max(_siguiente, time.monotonic() + segundos)


def demora_servidor(valor):
    if not valor:
        return 0
    if valor.strip().isdecimal():
        return int(valor)
    try:
        return max(0, parsedate_to_datetime(valor).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return 0


def consultar(artista, titulo):
    url = f'{API}/{quote(artista, safe="")}/{quote(titulo, safe="")}'
    request = Request(url, headers={'Accept': 'application/json', 'User-Agent': 'UPSpotify-Lyrics/1.0'})
    estado = 'error de conexión'
    for intento in range(INTENTOS):
        esperar_turno()
        try:
            with urlopen(request, timeout=TIMEOUT) as response:
                raw = response.read(LIMITE + 1)
            if len(raw) > LIMITE:
                return 'respuesta inválida', ''
            data = json.loads(raw)
        except HTTPError as error:
            retry_after = error.headers.get('Retry-After') if error.headers else None
            error.close()
            if error.code == 404:
                return 'sin coincidencia', ''
            estado = f'HTTP {error.code}'
            if error.code not in REINTENTABLES:
                return estado, ''
            pausa = max(2 ** intento, demora_servidor(retry_after))
            if error.code in (429, 503):
                aplazar(pausa)
        except OSError:
            estado = 'error de conexión'
            pausa = 2 ** intento
        except ValueError:
            return 'respuesta inválida', ''
        else:
            lyric = data.get('lyrics') if isinstance(data, dict) else None
            if isinstance(lyric, str) and lyric.strip():
                return 'encontrada', lyric.strip()
            return 'sin coincidencia', ''
        if intento + 1 < INTENTOS:
            time.sleep(pausa)
    return estado, ''


def una_linea(texto):
    return ' '.join(linea.strip() for linea in texto.splitlines() if linea.strip())


def guardar_letras_planas(salida, columnas, filas):
    guardar_csv(salida, columnas, (dict(fila, letra=una_linea(fila['letra'])) for fila in filas))


def validar_salida(catalogo, salida):
    if catalogo.resolve() == salida.resolve():
        raise ValueError('Elige un archivo de salida distinto del catálogo original.')


def reparar_formato(catalogo, salida):
    validar_salida(catalogo, salida)
    with catalogo.open(encoding='utf-8-sig', newline='') as archivo:
        reader = csv.reader(archivo, strict=True)
        columnas = next(reader, [])
        if not {'id_apple', 'artista', 'titulo', 'letra'}.issubset(columnas):
            raise ValueError('El catálogo debe tener id_apple, artista, titulo y letra.')
        repetidas = {campo for campo, cantidad in Counter(columnas).items() if cantidad > 1}
        if repetidas - {'letra'}:
            raise ValueError('Hay columnas repetidas adicionales. Revisa la cabecera del CSV.')

        posiciones_letra = [i for i, campo in enumerate(columnas) if campo == 'letra']
        conservar = [i for i, campo in enumerate(columnas) if campo != 'letra' or i == posiciones_letra[0]]
        cabecera = [columnas[i] for i in conservar]
        posicion_id = columnas.index('id_apple')
        filas = {}
        for datos in reader:
            if not datos:
                continue
            if len(datos) != len(columnas):
                raise ValueError(f'Fila mal formada cerca de la línea {reader.line_num}.')
            track_id = datos[posicion_id]
            if not (track_id.isascii() and track_id.isdecimal()) or track_id in filas:
                raise ValueError(f'ID de Apple inválido o repetido cerca de la línea {reader.line_num}.')
            letras = {una_linea(datos[i]) for i in posiciones_letra} - {''}
            if len(letras) > 1:
                raise ValueError(f'La pista {track_id} tiene textos distintos en las columnas letra.')
            fila = dict(zip(cabecera, (datos[i] for i in conservar)))
            fila['letra'] = next(iter(letras), '')
            filas[track_id] = fila

    guardar_csv(salida, cabecera, filas.values())
    print(f'{len(filas)} pistas guardadas en {salida} con una columna letra.')


def rellenar(catalogo, salida, hilos):
    if hilos < 1:
        raise ValueError('--hilos debe ser mayor que cero.')
    validar_salida(catalogo, salida)

    fields, rows = leer_csv(catalogo, ('id_apple', 'artista', 'titulo', 'letra'))
    if not rows:
        raise ValueError('El catálogo no contiene pistas.')
    pendientes = [row for row in rows.values() if not row['letra'].strip()
                  and row.get('estado_letra') != 'instrumental'
                  and row['artista'].strip() and row['titulo'].strip()]
    print(f'{len(rows)} pistas en el CSV. {len(pendientes)} celdas vacías por consultar.', flush=True)

    counts = Counter()
    with ThreadPoolExecutor(max_workers=hilos) as executor:
        futuros = {executor.submit(consultar, row['artista'].strip(), row['titulo'].strip()): row
                   for row in pendientes}
        for numero, futuro in enumerate(as_completed(futuros), 1):
            row = futuros[futuro]
            estado, letra = futuro.result()
            counts[estado] += 1
            if letra:
                row['letra'] = letra
            if numero == 1 or numero % 25 == 0 or numero == len(pendientes):
                print(f'{numero}/{len(pendientes)} consultas procesadas. {counts["encontrada"]} letras añadidas.',
                      flush=True)

    guardar_letras_planas(salida, fields, rows.values())
    print(f'CSV guardado en {salida}.')
    for estado, total in counts.most_common():
        print(f'{estado}: {total}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogo', type=Path, default=CATALOGO, help='CSV de entrada')
    parser.add_argument('--salida', type=Path, required=True, help='CSV nuevo con las letras añadidas')
    parser.add_argument('--hilos', type=int, default=4, help='Cantidad de consultas concurrentes')
    parser.add_argument('--solo-formato', action='store_true', help='Repara la columna letra de un CSV existente')
    args = parser.parse_args()
    try:
        if args.solo_formato:
            reparar_formato(args.catalogo, args.salida)
        else:
            rellenar(args.catalogo, args.salida, args.hilos)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
