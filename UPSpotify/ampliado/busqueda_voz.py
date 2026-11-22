"""Reconoce palabras en audio con Whisper multilingüe local."""

import argparse
import io
import os
from fractions import Fraction
from functools import lru_cache
from itertools import chain
from pathlib import Path
from threading import Lock

import numpy as np


MODELO = 'small'
FRECUENCIA = 16_000
MAX_MINUTOS = 15
MAX_BYTES = 64 * 1024 * 1024
TIEMPO_MUESTRA = Fraction(1, FRECUENCIA)
IDIOMAS = ('auto', 'es', 'en', 'pt', 'fr', 'it', 'de')
_reconocimiento = Lock()


class ReconocimientoOcupado(RuntimeError):
    pass


def _formato(audio):
    if audio.startswith((b'RIFF', b'RF64')) and audio[8:12] == b'WAVE':
        return 'wav'
    if audio.startswith(b'ID3') or (
        len(audio) >= 2 and audio[0] == 0xff
        and (audio[1] & 0xe0) == 0xe0 and (audio[1] & 0x06)
    ):
        return 'mp3'
    if audio.startswith(b'OggS'):
        return 'ogg'
    if audio.startswith(b'\x1a\x45\xdf\xa3'):
        return 'matroska'
    if audio[4:8] == b'ftyp':
        return 'mov'
    if audio.startswith(b'fLaC'):
        return 'flac'
    raise ValueError('Sube un archivo MP3, WAV, M4A, OGG, WebM o FLAC con audio.')


def _remuestrear(audio, av):
    max_muestras = MAX_MINUTOS * 60 * FRECUENCIA
    longitud = 0
    with av.open(io.BytesIO(audio), mode='r', format=_formato(audio)) as fuente:
        if not fuente.streams.audio:
            raise ValueError('El archivo no contiene una pista de audio.')
        remuestreador = av.AudioResampler(format='s16', layout='mono', rate=FRECUENCIA)
        for cuadro in chain(fuente.decode(audio=0), (None,)):
            if cuadro is not None:
                cuadro.pts = None
            for convertido in remuestreador.resample(cuadro):
                convertido.pts = longitud
                convertido.time_base = TIEMPO_MUESTRA
                longitud += convertido.samples
                if longitud > max_muestras:
                    raise ValueError(f'El audio puede durar hasta {MAX_MINUTOS} minutos.')
                yield convertido
    if longitud < FRECUENCIA // 2:
        raise ValueError('El archivo debe tener al menos medio segundo de audio.')


def _acelerar(cuadros, av):
    graph = av.filter.Graph()
    source = graph.add_abuffer(sample_rate=FRECUENCIA, format='s16', layout='mono', time_base=TIEMPO_MUESTRA)
    tempo = graph.add('atempo', '2.0')
    source.link_to(tempo)
    tempo.link_to(graph.add('abuffersink'))
    graph.configure()
    for cuadro in chain(cuadros, (None,)):
        graph.push(cuadro)
        while True:
            try:
                yield graph.pull().to_ndarray().ravel()
            except (av.error.BlockingIOError, av.error.EOFError):
                break


def _onda(audio, av):
    onda = np.concatenate(list(_acelerar(_remuestrear(audio, av), av)), dtype=np.float32)
    onda /= 32768.0
    if np.max(np.abs(onda), initial=0) < 0.001:
        raise ValueError('No se detectó señal audible en el archivo.')
    return onda


@lru_cache(maxsize=1)
def _modelo():
    try:
        from faster_whisper import WhisperModel
    except (ImportError, OSError) as error:
        raise RuntimeError('Instala las dependencias de voz de requirements-voz.txt.') from error

    ubicacion = os.environ.get('UPSPOTIFY_WHISPER_MODEL') or MODELO
    try:
        return WhisperModel(
            ubicacion, device='cpu', compute_type='int8',
            cpu_threads=min(8, os.cpu_count() or 1), local_files_only=True,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError('No se pudo abrir Whisper local. Ejecuta busqueda_voz.py --preparar.') from error


def transcribir(contenido: bytes, idioma: str = 'auto') -> str:
    """Devuelve el texto reconocido en el audio completo, sin traducir."""
    return _transcribir(lambda: contenido, idioma)


def transcribir_subida(archivo, tamano, idioma):
    """Lee la subida tras reservar el reconocedor."""
    def leer():
        if not 0 < tamano <= MAX_BYTES:
            raise ValueError('Sube un archivo de audio de hasta 64 MB.')
        contenido = archivo.read(tamano)
        if len(contenido) != tamano:
            raise ValueError('La subida quedó incompleta. Intenta otra vez.')
        return contenido

    return _transcribir(leer, idioma)


def _transcribir(leer, idioma):
    if idioma not in IDIOMAS:
        raise ValueError('Selecciona un idioma de reconocimiento válido.')
    try:
        import av
    except (ImportError, OSError) as error:
        raise RuntimeError('Instala las dependencias de voz de requirements-voz.txt.') from error

    if not _reconocimiento.acquire(blocking=False):
        raise ReconocimientoOcupado('Se está analizando otro audio. Intenta en unos momentos.')
    try:
        contenido = leer()
        if not contenido or len(contenido) > MAX_BYTES:
            raise ValueError('Sube un archivo de audio de hasta 64 MB.')
        try:
            onda = _onda(contenido, av)
        except av.error.FFmpegError as error:
            raise ValueError('No se pudo decodificar el audio. Prueba con un MP3 o WAV válido.') from error
        segmentos, _ = _modelo().transcribe(
            onda, language=None if idioma == 'auto' else idioma,
            task='transcribe', beam_size=3, condition_on_previous_text=False, vad_filter=True,
        )
        partes = (segmento.text for segmento in segmentos
                  if segmento.avg_logprob >= -1.3 and segmento.no_speech_prob < 0.85)
        texto = ' '.join(' '.join(partes).split())
        if sum(c.isalpha() for c in texto) < 2:
            raise ValueError('No se reconocieron palabras. Prueba un fragmento con la voz más clara.')
        return texto
    finally:
        _reconocimiento.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archivo', type=Path, nargs='?')
    parser.add_argument('--idioma', choices=IDIOMAS, default='auto')
    parser.add_argument('--preparar', action='store_true', help='descarga una vez el modelo multilingüe')
    opciones = parser.parse_args()
    if not opciones.preparar and opciones.archivo is None:
        parser.error('indica un archivo o usa --preparar')
    try:
        if opciones.preparar:
            from faster_whisper.utils import download_model

            print(download_model(MODELO))
        else:
            with opciones.archivo.open('rb') as archivo:
                print(transcribir(archivo.read(MAX_BYTES + 1), opciones.idioma))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
