"""Mide y verifica las reglas de búsqueda 10 + 3 del enunciado."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import urlopen


def leer(url, query, metodo='coseno'):
    addr = url.rstrip('/') + '/api/buscar?' + urlencode({'q': query, 'metodo': metodo})
    start = perf_counter()
    with urlopen(addr, timeout=30) as response:
        values = json.load(response)
    if metodo == 'llm' and values.get('metodo') != 'llm':
        raise ValueError('El servidor no ejecutó el método de embeddings solicitado.')
    return values['canciones'], (perf_counter() - start) * 1000


def medir(url, query, attempts, metodo='coseno'):
    leer(url, query, metodo)
    times = []
    for _ in range(attempts):
        tracks, elapsed = leer(url, query, metodo)
        times.append(elapsed)
        ids = {track['id'] for track in tracks}
        recommendations = [track['recomendaciones'] for track in tracks]
        scores = [track['similitud'] for track in tracks if 'similitud' in track]
        if (len(tracks) != 10 or len(ids) != 10 or scores != sorted(scores, reverse=True)
                or any(len(recs) != 3 or len({song['id'] for song in recs}) != 3
                       or any(song['id'] in ids for song in recs) for recs in recommendations)):
            raise ValueError(f'Falló la regla de búsqueda 10 + 3 para {query!r}.')
        if query == 'solo rock' and any(track.get('genero_modelo', track['genero']) != 'Rock' for track in tracks):
            raise ValueError('Falló el filtro de género escrito.')
    return {'consulta': query, 'resultados_distintos': 10, 'recomendaciones_por_resultado': 3,
            'recomendaciones_en_top_10': 0, 'latencia_mediana_ms_local': round(median(times), 1),
            'ejecuciones': len(times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    parser.add_argument('--metodo', choices=('coseno', 'llm'), default='coseno')
    parser.add_argument('--salida', type=Path)
    args = parser.parse_args()
    with urlopen(args.url.rstrip('/') + '/api/inicio', timeout=30) as response:
        commercial = json.load(response).get('tipo_catalogo') == 'comercial'
    queries = ('Gasolina Daddy Yankee', 'Enter Sandman Metallica') if commercial else ('te quiero', 'night sky')
    model = 'Qwen3-Embedding y similitud coseno' if args.metodo == 'llm' else 'TF-IDF y similitud coseno'
    report = {'metodo': model,
              'casos': [medir(args.url, query, 5, args.metodo) for query in (*queries, 'solo rock')],
              'limite': 'Prueba funcional y tiempo local; no evalúa pertinencia humana ni una publicación web.'}
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(content + '\n', encoding='utf-8')
    print(content)


if __name__ == '__main__':
    main()
