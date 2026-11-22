"""Entrena y evalúa un clasificador de género musical a partir de audio local."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


CARPETA = Path(__file__).resolve().parent
PARTICIONES = ("entrenamiento", "validacion", "prueba")
COLUMNAS = {"track_id", "genero", "particion", "artista_id"}
FRECUENCIA = 22050
SEGUNDOS = 30
VERSION_MODELO = 1


def leer_catalogo(archivo):
    with archivo.open(encoding="utf-8-sig", newline="") as entrada:
        lector = csv.DictReader(entrada)
        faltantes = COLUMNAS.difference(lector.fieldnames or ())
        if faltantes:
            raise ValueError(f"Columnas faltantes en el catálogo: {', '.join(sorted(faltantes))}")
        filas = []
        ids = set()
        particion_por_artista = {}
        for numero, fila in enumerate(lector, start=2):
            fila = {k: (v or "").strip() for k, v in fila.items() if k is not None}
            if any(not fila[c] for c in COLUMNAS):
                raise ValueError(f"Faltan datos obligatorios en la línea {numero} del catálogo.")
            pista = fila["track_id"]
            artista = fila["artista_id"]
            particion = fila["particion"]
            if pista in ids or particion not in PARTICIONES:
                raise ValueError(f"ID duplicado o partición inválida en la línea {numero}: {pista}, {particion}.")
            if particion_por_artista.setdefault(artista, particion) != particion:
                raise ValueError(f"El artista {artista} aparece en más de una partición.")
            ids.add(pista)
            filas.append(fila)
    if not filas:
        raise ValueError("El catálogo no contiene canciones.")
    return filas


def buscar_audio(carpeta, fila):
    pista = fila["track_id"]
    opciones = [Path(f"{pista}.mp3"), Path(f"{pista}.low.mp3"), Path(f"{pista}.wav")]
    if fila.get("archivo_audio_mtg"):
        ruta_mtg = Path(fila["archivo_audio_mtg"])
        opciones.extend((ruta_mtg, ruta_mtg.with_suffix(".low.mp3"), ruta_mtg.with_suffix(".wav")))
    for opcion in opciones:
        archivo = (carpeta / opcion).resolve()
        if archivo.is_relative_to(carpeta) and archivo.is_file():
            return archivo
    return None


def extraer_atributos(archivo):
    import librosa
    import numpy as np

    onda, frecuencia = librosa.load(str(archivo), sr=FRECUENCIA, mono=True, duration=SEGUNDOS)
    if onda.size < frecuencia or not np.isfinite(onda).all() or np.max(np.abs(onda)) < 1e-5:
        raise ValueError("El archivo requiere al menos un segundo de audio válido y audible.")

    espectro = np.abs(librosa.stft(onda))
    potencia = espectro ** 2
    mel = librosa.feature.melspectrogram(S=potencia, sr=frecuencia)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=20)
    atributos = (
        mfcc,
        librosa.feature.delta(mfcc),
        librosa.feature.chroma_stft(S=potencia, sr=frecuencia),
        librosa.feature.spectral_centroid(S=espectro, sr=frecuencia),
        librosa.feature.spectral_bandwidth(S=espectro, sr=frecuencia),
        librosa.feature.spectral_rolloff(S=espectro, sr=frecuencia),
        librosa.feature.zero_crossing_rate(onda),
        librosa.feature.rms(S=espectro),
    )
    return np.concatenate([medida for item in atributos for medida in (item.mean(axis=1), item.std(axis=1))])


def generar_matriz(registros):
    x = []
    y = []
    for fila, archivo in registros:
        try:
            x.append(extraer_atributos(archivo))
        except (OSError, ValueError, RuntimeError) as error:
            raise ValueError(f"No se pudo procesar {archivo}: {error}") from error
        y.append(fila["genero"])
    return x, y


def evaluar(modelo, registros, clases):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    x, y = generar_matriz(registros)
    predicciones = modelo.predict(x)
    return {
        "n_canciones": len(y),
        "exactitud": accuracy_score(y, predicciones),
        "f1_macro": f1_score(y, predicciones, labels=clases, average="macro", zero_division=0),
        "detalle_por_clase": classification_report(y, predicciones, labels=clases, output_dict=True, zero_division=0),
        "matriz_confusion": {
            "filas": "género del catálogo",
            "columnas": "género predicho",
            "orden_etiquetas": clases,
            "valores": confusion_matrix(y, predicciones, labels=clases).tolist(),
        },
    }


def entrenar(args):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    carpeta_audio = args.audio_dir.resolve()
    if not carpeta_audio.is_dir():
        raise ValueError(f"La carpeta de audio no existe: {carpeta_audio}")
    filas = leer_catalogo(args.catalogo)
    clases = sorted({fila["genero"] for fila in filas})
    if len(clases) < 2:
        raise ValueError("Se necesitan al menos dos géneros para entrenar el clasificador.")
    disponibles = {particion: [] for particion in PARTICIONES}
    faltantes = Counter()
    for fila in filas:
        particion = fila["particion"]
        if archivo := buscar_audio(carpeta_audio, fila):
            disponibles[particion].append((fila, archivo))
        else:
            faltantes[particion] += 1

    cobertura = {
        particion: Counter(fila["genero"] for fila, _ in registros)
        for particion, registros in disponibles.items()
    }
    for particion in ("entrenamiento", "prueba"):
        sin_audio = sorted(set(clases) - cobertura[particion].keys())
        if sin_audio:
            raise ValueError(f"Faltan audios de {particion} para: {', '.join(sin_audio)}.")

    x, y = generar_matriz(disponibles["entrenamiento"])
    modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    modelo.fit(x, y)
    reporte = {
        "audio": f"Primeros {SEGUNDOS} s disponibles, mono a {FRECUENCIA} Hz",
        "clases": clases,
        "canciones_con_audio": {
            particion: {clase: conteos[clase] for clase in clases}
            for particion, conteos in cobertura.items()
        },
        "canciones_sin_audio": {particion: faltantes[particion] for particion in PARTICIONES},
    }
    if set(cobertura["validacion"]) == set(clases):
        reporte["validacion"] = evaluar(modelo, disponibles["validacion"], clases)
    else:
        reporte["validacion"] = "Sin evaluación porque falta audio de uno o más géneros."
    reporte["prueba"] = evaluar(modelo, disponibles["prueba"], clases)

    joblib.dump({"version": VERSION_MODELO, "clasificador": modelo}, args.modelo)
    return reporte


def predecir(args):
    import joblib

    datos = joblib.load(args.modelo)
    if datos.get("version") != VERSION_MODELO:
        raise ValueError("El modelo se generó con una versión incompatible del extractor.")
    modelo = datos["clasificador"]
    atributos = extraer_atributos(args.archivo)
    puntajes = modelo.predict_proba([atributos])[0]
    orden = sorted(zip(modelo.classes_, puntajes), key=lambda par: par[1], reverse=True)
    return {
        "archivo": str(args.archivo),
        "genero_predicho": str(orden[0][0]),
        "puntajes_modelo": {str(clase): float(valor) for clase, valor in orden},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Dependencias: pip install librosa scikit-learn")
    comandos = parser.add_subparsers(dest="comando", required=True)

    train = comandos.add_parser("entrenar", help="Entrenar y medir el modelo con las particiones del catálogo.")
    train.add_argument("--catalogo", type=Path, default=CARPETA / "catalogo_upspotify.csv")
    train.add_argument("--audio-dir", type=Path, required=True, help="Carpeta de MP3 o WAV locales.")
    train.add_argument("--modelo", type=Path, default=CARPETA / "modelo_genero.joblib")
    train.add_argument("--reporte", type=Path, help="Ruta opcional del informe JSON.")

    predict = comandos.add_parser("predecir", help="Estimar el género de un archivo de audio nuevo.")
    predict.add_argument("archivo", type=Path, help="Ruta de un MP3 o WAV.")
    predict.add_argument("--modelo", type=Path, default=CARPETA / "modelo_genero.joblib", help="Modelo local generado por entrenar.")
    args = parser.parse_args()

    try:
        resultado = entrenar(args) if args.comando == "entrenar" else predecir(args)
        contenido = json.dumps(resultado, ensure_ascii=False, indent=2)
        if args.comando == "entrenar" and args.reporte:
            args.reporte.write_text(contenido + "\n", encoding="utf-8")
        print(contenido)
    except ImportError as error:
        parser.exit(2, f"No se pudieron cargar las dependencias. Instala librosa y scikit-learn. {error}\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
