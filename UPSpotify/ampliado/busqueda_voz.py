"""Reconoce palabras de un fragmento de audio con Whisper multilingüe local."""

import argparse
import io
import os
from functools import lru_cache
from itertools import chain
from pathlib import Path
from threading import Lock

import numpy as np


MODELO = 'small'
FRECUENCIA = 16_000
MAX_SEGUNDOS = 25
MAX_BYTES = 16 * 1024 * 1024
IDIOMAS = ('auto', 'es', 'en', 'pt', 'fr', 'it', 'de')
_reconocimiento = Lock()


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


def _onda(audio, av):
    formato = _formato(audio)
    max_muestras = MAX_SEGUNDOS * FRECUENCIA
    onda = np.empty(max_muestras, dtype=np.float32)
    longitud = 0
    with av.open(io.BytesIO(audio), mode='r', format=formato) as fuente:
        if not fuente.streams.audio:
            raise ValueError('El archivo no contiene una pista de audio.')
        remuestreador = av.AudioResampler(format='s16', layout='mono', rate=FRECUENCIA)
        for cuadro in chain(fuente.decode(audio=0), (None,)):
            if cuadro is not None:
                cuadro.pts = None
            for convertido in remuestreador.resample(cuadro):
                muestras = convertido.to_ndarray().ravel()[:max_muestras - longitud]
                onda[longitud:longitud + muestras.size] = muestras
                longitud += muestras.size
            if longitud == max_muestras:
                break
    if longitud < FRECUENCIA // 2:
        raise ValueError('El fragmento debe tener al menos medio segundo de audio.')
    onda = onda[:longitud]
    onda /= 32768.0
    if np.max(np.abs(onda)) < 0.001:
        raise ValueError('No se detectó señal audible en el fragmento.')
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
    """Devuelve el texto reconocido en los primeros 25 segundos, sin traducir."""
    if not contenido or len(contenido) > MAX_BYTES:
        raise ValueError('Sube un fragmento de audio de hasta 16 MB.')
    if idioma not in IDIOMAS:
        raise ValueError('Selecciona un idioma de reconocimiento válido.')
    try:
        import av
    except (ImportError, OSError) as error:
        raise RuntimeError('Instala las dependencias de voz de requirements-voz.txt.') from error

    if not _reconocimiento.acquire(blocking=False):
        raise RuntimeError('El reconocedor de voz está atendiendo otro fragmento. Vuelve a intentar.')
    try:
        try:
            onda = _onda(contenido, av)
        except av.error.FFmpegError as error:
            raise ValueError('No se pudo decodificar el audio. Prueba con un MP3 o WAV válido.') from error
        segmentos, _ = _modelo().transcribe(
            onda, language=None if idioma == 'auto' else idioma,
            task='transcribe', beam_size=3, condition_on_previous_text=False,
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
