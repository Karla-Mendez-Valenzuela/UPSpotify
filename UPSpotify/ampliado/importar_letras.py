"""Incorpora letras con autorización de almacenamiento y publicación al catálogo."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile


CATALOGO = Path(__file__).resolve().parent.parent / 'catalogo_artistas_conocidos.csv'
CAMPOS_LETRA = ('letra', 'fuente_letra', 'licencia_letra')


def leer_csv(path, required):
    with path.open(encoding='utf-8-sig', newline='') as source:
        reader = csv.DictReader(source, strict=True)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path.name}: faltan las columnas {', '.join(sorted(missing))}.")
        if len(fields) != len(set(fields)):
            raise ValueError(f'{path.name}: hay columnas repetidas.')
        rows = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'{path.name}: fila mal formada cerca de la línea {reader.line_num}.')
            track_id = row['id_apple']
            if not track_id.isascii() or not track_id.isdecimal() or track_id in rows:
                raise ValueError(f'{path.name}: ID de Apple inválido o repetido cerca de la línea {reader.line_num}.')
            rows[track_id] = row
    return fields, rows


def guardar_csv(path, fields, rows):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, encoding='utf-8', newline='', mode='w') as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def actualizar_catalogo(catalog, source=None):
    fields, rows = leer_csv(catalog, ('id_apple', 'estado_letra'))
    if not rows:
        raise ValueError('El catálogo está vacío.')
    added_fields = [field for field in CAMPOS_LETRA if field not in fields]
    updates = {}
    if source is not None:
        if source.resolve() == catalog.resolve():
            raise ValueError('Usa un archivo de letras separado como origen.')
        _, updates = leer_csv(source, ('id_apple', *CAMPOS_LETRA))
    for track_id, update in updates.items():
        if track_id not in rows:
            raise ValueError(f'La pista {track_id} no existe en el catálogo.')
        lyric_fields = {field: update[field].strip() for field in CAMPOS_LETRA}
        if not all(lyric_fields.values()):
            raise ValueError(f'La pista {track_id} necesita letra o fragmento, fuente y licencia.')
        state = (update.get('estado_letra') or 'texto autorizado').strip()
        if state not in ('texto autorizado', 'fragmento autorizado'):
            raise ValueError(f'La pista {track_id} tiene un estado de letra inválido.')
        current = rows[track_id]
        if state == 'fragmento autorizado' and current.get('letra', '').strip() and current['estado_letra'] != state:
            raise ValueError(f'La pista {track_id} ya tiene una letra completa.')
        current.update(lyric_fields, estado_letra=state)
    if updates or added_fields:
        guardar_csv(catalog, [*fields, *added_fields], rows.values())
    with_lyrics = sum(bool(row.get('letra', '').strip()) for row in rows.values())
    return len(updates), with_lyrics, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archivo', type=Path, nargs='?', help='CSV con id_apple, letra, fuente_letra y licencia_letra')
    parser.add_argument('--catalogo', type=Path, default=CATALOGO)
    args = parser.parse_args()
    try:
        imported, complete, total = actualizar_catalogo(args.catalogo, args.archivo)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f'{exc}\n')
    print(f'{imported} letras importadas. {complete}/{total} fichas con texto.')


if __name__ == '__main__':
    main()
