"""Extrae representaciones musicales con el Discogs-EffNet oficial de Essentia.

Pesos y licencia CC BY-NC-SA 4.0 del Music Technology Group (UPF):
https://essentia.upf.edu/models.html#discogs-effnet
https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx

Alonso-Jiménez, Serra y Bogdanov, Music Representation Learning Based on
Editorial Metadata from Discogs, ISMIR 2022. El preprocesado sigue los
parámetros de TensorflowInputMusiCNN y TensorflowPredictEffnetDiscogs.
"""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from scipy import fft, signal
import soundfile as sf


VERSION_DISCOGS = "discogs-effnet-v1-musicnn-12s"
PESOS = Path(__file__).resolve().parent / "modelos" / "discogs-effnet-bsdynamic-1.onnx"
SHA256_PESOS = "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c"
N_RASGOS_DISCOGS = 1280
N_VECTOR_DISCOGS = 1680
FRECUENCIA = 16000
SEGUNDOS = 12
FFT = 512
SALTO = 256
MEL_BANDS = 96
PASOS = 128
SALTO_TRAMAS = 62
MAX_TRAMAS = 6

_INICIAR = Lock()


@lru_cache(maxsize=1)
def _banco_mel():
    # Slaney usa un eje lineal bajo 1 kHz y logarítmico por encima.
    nyquist = FRECUENCIA / 2
    paso_lineal = 200 / 3
    paso_log = np.log(6.4) / 27
    mel_umbral = 1000 / paso_lineal
    max_mel = mel_umbral + np.log(nyquist / 1000) / paso_log
    centros_mel = np.linspace(0, max_mel, MEL_BANDS + 2)
    hz = np.where(centros_mel < mel_umbral, centros_mel * paso_lineal,
                  1000 * np.exp((centros_mel - mel_umbral) * paso_log))
    frecuencias = fft.rfftfreq(FFT, 1 / FRECUENCIA)
    pendientes = hz[:, None] - frecuencias[None, :]
    incrementos = np.diff(hz)
    sube = -pendientes[:-2] / incrementos[:-1, None]
    baja = pendientes[2:] / incrementos[1:, None]
    banco = np.maximum(0, np.minimum(sube, baja))
    banco *= (2 / (hz[2:] - hz[:-2]))[:, None]
    return banco.astype(np.float32), np.hanning(FFT).astype(np.float32)


def _leer_mono(archivo, segundos):
    with sf.SoundFile(archivo) as audio:
        frecuencia = audio.samplerate
        muestras = audio.read(segundos * frecuencia, dtype="float32", always_2d=True).mean(axis=1)
    if muestras.size < 2 * frecuencia or not np.isfinite(muestras).all() or np.max(np.abs(muestras)) < 1e-5:
        raise ValueError("Se requieren al menos dos segundos de audio válido y audible.")
    if frecuencia != FRECUENCIA:
        muestras = signal.resample_poly(muestras, FRECUENCIA, frecuencia)
    return muestras


def _tramas_mel(muestras):
    banco, ventana = _banco_mel()
    padded = np.pad(muestras, (FFT // 2, FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::SALTO]
    potencia = np.square(np.abs(fft.rfft(frames * ventana, axis=1, workers=1)))
    mel = np.log10(1 + 10000 * (potencia @ banco.T))
    if mel.shape[0] < PASOS:
        mel = np.pad(mel, ((0, PASOS - mel.shape[0]), (0, 0)), mode="edge")
    inicios = np.arange(0, mel.shape[0] - PASOS + 1, SALTO_TRAMAS)
    if len(inicios) > MAX_TRAMAS:
        inicios = inicios[np.linspace(0, len(inicios) - 1, MAX_TRAMAS, dtype=int)]
    return np.stack([mel[start : start + PASOS] for start in inicios])


class ExtractorDiscogs:
    """Reutiliza una sesión CPU para audio en disco o archivos en memoria."""

    def __init__(self, pesos=PESOS):
        if not Path(pesos).is_file():
            raise FileNotFoundError(f"No se encontraron los pesos de Discogs-EffNet: {pesos}")
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1
        opciones.inter_op_num_threads = 1
        self.sesion = ort.InferenceSession(str(pesos), sess_options=opciones,
                                          providers=["CPUExecutionProvider"])

    def extraer(self, archivo, segundos=SEGUNDOS):
        """Devuelve los 1280 valores del embedding y las 400 activaciones medias."""
        tramas = _tramas_mel(_leer_mono(archivo, segundos))
        representacion, estilos = self.sesion.run(["embeddings", "activations"], {"melspectrogram": tramas})
        return representacion.mean(axis=0), estilos.mean(axis=0)

    def __call__(self, archivo, segundos=SEGUNDOS):
        """Devuelve un único vector de audio de 1280 elementos."""
        tramas = _tramas_mel(_leer_mono(archivo, segundos))
        representacion, = self.sesion.run(["embeddings"], {"melspectrogram": tramas})
        return representacion.mean(axis=0)


@lru_cache(maxsize=1)
def _extractor_por_defecto():
    return ExtractorDiscogs()


def crear_extractor(pesos=None):
    if pesos is not None:
        return ExtractorDiscogs(pesos)
    with _INICIAR:
        return _extractor_por_defecto()


def embedding_discogs(archivo, segundos=SEGUNDOS):
    """Carga el modelo al primer uso y extrae un vector de la canción."""
    return crear_extractor()(archivo, segundos)


def vector_discogs(archivo, segundos=SEGUNDOS):
    """Concatena 1280 valores latentes y 400 activaciones de estilos Discogs."""
    return np.concatenate(crear_extractor().extraer(archivo, segundos))
