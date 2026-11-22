"""Rellena celdas vacías de letra con textos de un CSV local."""

import argparse
import csv
from pathlib import Path

from importar_letras import CATALOGO, guardar_csv, leer_csv


def rellenar(catalogo, letras, salida):
    if salida.resolve() in (catalogo.resolve(), letras.resolve()):
        raise ValueError('Indica una ruta de salida distinta de las dos entradas.')

    fields, tracks = leer_csv(catalogo, ('id_apple', 'letra'))
    _, lyrics = leer_csv(letras, ('id_apple', 'letra'))
    if not tracks:
        raise ValueError('El catálogo no contiene pistas.')

    added = 0
    already_filled = 0
    blank = 0
    instrumental = 0
    unknown = []
    for track_id, source in lyrics.items():
        text = source['letra'].strip()
        if not text:
            blank += 1
            continue
        track = tracks.get(track_id)
        if track is None:
            unknown.append(track_id)
            continue
        if track['letra'].strip():
            already_filled += 1
            continue
        if track.get('estado_letra') == 'instrumental':
            instrumental += 1
            continue
        track['letra'] = text
        added += 1

    guardar_csv(salida, fields, tracks.values())
    print(f'{salida} guardado con {len(tracks)} pistas y {added} letras añadidas.')
    print(f'Entradas omitidas. {already_filled} con letra previa, {blank} vacías, '
          f'{instrumental} instrumentales y {len(unknown)} con ID desconocido.')
    if unknown:
        print('Primeros IDs desconocidos', ', '.join(unknown[:5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('letras', type=Path, help='CSV local con las columnas id_apple y letra')
    parser.add_argument('--catalogo', type=Path, default=CATALOGO, help='CSV base de UPSpotify')
    parser.add_argument('--salida', type=Path, required=True, help='Ruta de la copia con las letras añadidas')
    args = parser.parse_args()
    try:
        rellenar(args.catalogo, args.letras, args.salida)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
