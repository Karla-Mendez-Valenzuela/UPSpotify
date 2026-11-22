"""Índice semántico de UPSpotify con el modelo local Qwen3-Embedding-0.6B."""

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import BadZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
CATALOGO = HERE.parent / 'catalogo_artistas_conocidos.csv'
MODELO_EMBEDDINGS = 'qwen3-embedding:0.6b'
DIMENSIONES = 512
VERSION_INDICE = 1
OLLAMA = 'http://127.0.0.1:11434'
CLIENTE = build_opener(ProxyHandler({}))
INSTRUCCION = (
    'Retrieve relevant songs from a music catalog based on the query, including title, '
    'artist, album, music genre, or lyrics when available.'
)


class EmbeddingsNoDisponibles(RuntimeError):
    """Indica que el índice o el servicio local requerido aún no está listo."""


def _ollama(ruta, datos=None, timeout=20):
    payload = json.dumps(datos).encode('utf-8') if datos is not None else None
    solicitud = Request(OLLAMA + ruta, data=payload, headers={'Content-Type': 'application/json'})
    try:
        with CLIENTE.open(solicitud, timeout=timeout) as respuesta:
            return json.load(respuesta)
    except (URLError, OSError, ValueError) as exc:
        raise EmbeddingsNoDisponibles(
            f'No se pudo consultar Ollama para {MODELO_EMBEDDINGS}. '
            'Comprueba que Ollama esté iniciado y que el modelo esté instalado.'
        ) from exc


def _modelo_digest():
    modelos = _ollama('/api/tags').get('models', [])
    for modelo in modelos:
        if modelo.get('name') == MODELO_EMBEDDINGS and modelo.get('digest'):
            return modelo['digest']
    raise EmbeddingsNoDisponibles(f'Instala el modelo con: ollama pull {MODELO_EMBEDDINGS}')


def _vectores(textos, timeout=90):
    respuesta = _ollama('/api/embed', {
        'model': MODELO_EMBEDDINGS,
        'input': textos,
        'dimensions': DIMENSIONES,
        'keep_alive': '30m',
        'options': {'num_ctx': 4096},
    }, timeout=timeout)
    try:
        vectores = np.array(respuesta['embeddings'], dtype=np.float32)
    except (KeyError, TypeError, ValueError) as exc:
        raise EmbeddingsNoDisponibles('Ollama no devolvió los embeddings esperados.') from exc
    if vectores.shape != (len(textos), DIMENSIONES) or not np.isfinite(vectores).all():
        raise EmbeddingsNoDisponibles('Los embeddings devueltos tienen dimensiones o valores inválidos.')
    normas = np.linalg.norm(vectores, axis=1, keepdims=True)
    if np.any(normas == 0):
        raise EmbeddingsNoDisponibles('Ollama devolvió al menos un embedding vacío.')
    return vectores / normas


def _documento(fila):
    campos = (
        ('Canción', 'titulo'), ('Artista', 'artista'), ('Créditos', 'artista_acreditado'),
        ('Álbum', 'album'), ('Categoría', 'categoria'), ('Género', 'genero'),
        ('Estilo', 'subgenero'), ('Letra', 'letra'),
    )
    return '\n'.join(f"{etiqueta}: {' '.join(fila[columna].split())}" for etiqueta, columna in campos
                     if (fila.get(columna) or '').strip())


def _indice_para(csv_path):
    return HERE / 'modelos' / f'{Path(csv_path).stem}.qwen3.npz'


def _firma(contenido):
    return hashlib.sha256(contenido).hexdigest()


def _leer_indice(archivo):
    try:
        with np.load(archivo, allow_pickle=False) as datos:
            if int(datos['version']) != VERSION_INDICE or str(datos['modelo']) != MODELO_EMBEDDINGS:
                raise ValueError('la versión del índice no corresponde')
            vectores = datos['vectores']
            documentos = datos['documentos']
            if (vectores.shape != (len(documentos), DIMENSIONES)
                    or vectores.dtype != np.float32 or not np.isfinite(vectores).all()):
                raise ValueError('el índice contiene vectores inválidos')
            return str(datos['firma_csv']), str(datos['modelo_digest']), documentos, vectores
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise EmbeddingsNoDisponibles('Prepara el índice con: python busqueda_embeddings.py --catalogo tu_catalogo.csv') from exc


def _guardar_indice(archivo, firma_csv, modelo_digest, documentos, vectores):
    archivo.parent.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with NamedTemporaryFile(dir=archivo.parent, suffix='.tmp', delete=False) as flujo:
            temporal = Path(flujo.name)
            np.savez(flujo, version=VERSION_INDICE, modelo=MODELO_EMBEDDINGS, modelo_digest=modelo_digest,
                     firma_csv=firma_csv, documentos=documentos, vectores=vectores)
        temporal.replace(archivo)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


class IndiceEmbeddings:
    """Vectores normalizados, en el mismo orden que las filas del CSV."""

    def __init__(self, csv_path, *, contenido_csv=None):
        archivo = _indice_para(csv_path)
        firma, modelo_digest, _, self.vectores = _leer_indice(archivo)
        contenido = Path(csv_path).read_bytes() if contenido_csv is None else contenido_csv
        if firma != _firma(contenido):
            raise EmbeddingsNoDisponibles('El índice semántico necesita actualizarse para este CSV.')
        if modelo_digest != _modelo_digest():
            raise EmbeddingsNoDisponibles('El índice semántico necesita actualizarse para el modelo instalado.')
        self.vectores.setflags(write=False)

    def puntuaciones(self, query):
        texto = f'Instruct: {INSTRUCCION}\nQuery:{query}'
        vector = _vectores([texto])[0]
        return self.vectores @ vector


def preparar_indice(csv_path, lote=64):
    contenido = Path(csv_path).read_bytes()
    firma_csv = _firma(contenido)
    modelo_digest = _modelo_digest()
    with io.StringIO(contenido.decode('utf-8-sig'), newline='') as flujo:
        textos = [_documento(fila) for fila in csv.DictReader(flujo)]
    if not textos or any(not texto for texto in textos):
        raise ValueError('El catálogo debe contener al menos una pista y texto para cada fila.')
    documentos = np.array([_firma(texto.encode('utf-8')) for texto in textos], dtype='S64')
    archivo = _indice_para(csv_path)
    parcial = archivo.with_suffix('.parcial.npz')

    reutilizables = {}
    for anterior in (archivo, parcial):
        try:
            _, hash_modelo, firmas, vectores = _leer_indice(anterior)
        except EmbeddingsNoDisponibles:
            continue
        if hash_modelo == modelo_digest:
            reutilizables.update(zip(firmas, vectores))

    por_documento = dict(zip(documentos, textos))
    faltantes = [firma for firma in por_documento if firma not in reutilizables]
    print(f'{len(textos)} pistas. {len(reutilizables.keys() & por_documento.keys())} textos ya indexados, '
          f'{len(faltantes)} pendientes.', flush=True)
    inicio = tiempo_checkpoint = time.monotonic()
    for pos in range(0, len(faltantes), lote):
        firmas = faltantes[pos:pos + lote]
        embeddings = _vectores([por_documento[firma] for firma in firmas], timeout=120)
        reutilizables.update(zip(firmas, embeddings))
        if pos == 0 or time.monotonic() - tiempo_checkpoint >= 24:
            preparados = sorted(reutilizables.keys() & por_documento.keys())
            _guardar_indice(parcial, firma_csv, modelo_digest, np.array(preparados, dtype='S64'),
                            np.stack([reutilizables[firma] for firma in preparados]))
            tiempo_checkpoint = time.monotonic()
            hechos = pos + len(firmas)
            print(f'{hechos}/{len(faltantes)} textos nuevos en {tiempo_checkpoint - inicio:.1f} s.', flush=True)

    if _firma(Path(csv_path).read_bytes()) != firma_csv:
        raise EmbeddingsNoDisponibles('El CSV cambió durante la indexación. Vuelve a ejecutar el comando.')
    _guardar_indice(archivo, firma_csv, modelo_digest, documentos,
                    np.stack([reutilizables[firma] for firma in documentos]))
    parcial.unlink(missing_ok=True)
    print(f'Índice validado: {len(textos)} pistas × {DIMENSIONES} dimensiones en {archivo.name}.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalogo', type=Path, default=CATALOGO)
    parser.add_argument('--lote', type=int, default=64, help='Textos procesados por petición a Ollama.')
    args = parser.parse_args()
    if not 1 <= args.lote <= 256:
        parser.error('El tamaño de lote debe estar entre 1 y 256.')
    try:
        preparar_indice(args.catalogo, args.lote)
    except (EmbeddingsNoDisponibles, OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
