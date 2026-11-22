"""Extrae vectores musicales con el transformador oficial Discogs-MAEST.

Pesos y licencia CC BY-NC-SA 4.0 del Music Technology Group (UPF):
https://essentia.upf.edu/models.html#maest
https://essentia.upf.edu/models/feature-extractors/maest/discogs-maest-5s-pw-2.onnx
https://creativecommons.org/licenses/by-nc-sa/4.0/

UPSpotify adapta esos pesos sin reentrenarlos. Conserva las operaciones hasta
layer_06_embeddings (séptimo bloque) con onnx.utils.extract_model y aplica
cuantización dinámica QInt8 por canal a los pesos constantes de MatMul/Gemm
con ONNX Runtime. La adaptación conserva la licencia CC BY-NC-SA 4.0.

Alonso-Jiménez, Serra y Bogdanov, Efficient Supervised Training of Audio
Transformers for Music Representation Learning, ISMIR 2023.
"""

from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
import onnxruntime as ort
from scipy import fft

from representacion_discogs import FFT, SALTO, _banco_mel, _leer_mono


VERSION_MAEST = "discogs-maest-5s-pw-2-layer7-12s-int8"
PESOS_MAEST = Path(__file__).resolve().parent / "modelos" / "discogs-maest-5s-layer7-int8.onnx"
SHA256_PESOS_MAEST = "47407be9381aeb8fee886ea5ede2815b7109d23371d0d72ceba7559958157190"
SHA256_PESOS_ORIGINALES = "9354ce7b9588f7565fcb2688fd7af22941917c56f178d592e3a598097ed4ca88"
N_VECTOR_MAEST = 2304
SEGUNDOS_MAEST = 12
PASOS_MAEST = 316
MEDIA_MAEST = np.float32(2.06755686098554)
ESCALA_MAEST = np.float32(1 / (2 * 1.268292820667291))
_INICIAR = Lock()


def _ventanas(archivo, segundos):
    muestras = _leer_mono(archivo, segundos)
    banco, ventana = _banco_mel()
    padded = np.pad(muestras, (FFT // 2, FFT // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::SALTO]
    potencia = np.square(np.abs(fft.rfft(frames * ventana, axis=1, workers=1)))
    mel = (np.log10(1 + 10000 * (potencia @ banco.T)) - MEDIA_MAEST) * ESCALA_MAEST
    if mel.shape[0] < PASOS_MAEST:
        mel = np.pad(mel, ((0, PASOS_MAEST - mel.shape[0]), (0, 0)), mode="edge")
    final = mel.shape[0] - PASOS_MAEST
    posiciones = (0, final) if final >= PASOS_MAEST // 2 else (final // 2,)
    return np.stack([mel[i:i + PASOS_MAEST] for i in posiciones])


class ExtractorMaest:
    """Sesión CPU reutilizable del extractor de cinco segundos."""

    def __init__(self, pesos=PESOS_MAEST):
        if not Path(pesos).is_file():
            raise FileNotFoundError(f"No se encontraron los pesos de MAEST: {pesos}")
        opciones = ort.SessionOptions()
        opciones.intra_op_num_threads = 1
        opciones.inter_op_num_threads = 1
        self.sesion = ort.InferenceSession(str(pesos), sess_options=opciones,
                                          providers=["CPUExecutionProvider"])
        entrada = self.sesion.get_inputs()[0]
        self.entrada = entrada.name
        self.lote_unico = entrada.shape[0] == 1
        disponibles = {item.name for item in self.sesion.get_outputs()}
        # La exportación ONNX numera los bloques del transformador desde cero.
        nombres_capa = ("layer_06_embeddings", "PartitionedCall/Identity_7", "Identity_7")
        self.salida = next((nombre for nombre in nombres_capa if nombre in disponibles), None)
        if not self.salida:
            raise ValueError(f"No se encontró en MAEST la salida de la séptima capa: {sorted(disponibles)}")
        self.opciones = ort.RunOptions()
        self.opciones.only_execute_path_to_fetches = True

    def __call__(self, archivo, segundos=SEGUNDOS_MAEST):
        ventanas = _ventanas(archivo, segundos)
        lotes = (ventanas[i:i + 1] for i in range(len(ventanas))) if self.lote_unico else (ventanas,)
        tokens = np.concatenate([self.sesion.run([self.salida], {self.entrada: lote}, self.opciones)[0]
                                for lote in lotes], axis=0)
        if tokens.ndim == 4 and tokens.shape[1] == 1:
            tokens = tokens[:, 0]
        resumen = np.concatenate((tokens[:, 0], tokens[:, 1], tokens[:, 2:].mean(axis=1)), axis=1)
        return resumen.mean(axis=0)


@lru_cache(maxsize=1)
def _extractor_por_defecto():
    return ExtractorMaest()


def crear_extractor_maest(pesos=None):
    if pesos is not None:
        return ExtractorMaest(pesos)
    with _INICIAR:
        return _extractor_por_defecto()


def vector_maest(archivo, segundos=SEGUNDOS_MAEST):
    """Concatena CLS, DIST y el promedio de tokens de audio, en 2304 valores."""
    return crear_extractor_maest()(archivo, segundos)
