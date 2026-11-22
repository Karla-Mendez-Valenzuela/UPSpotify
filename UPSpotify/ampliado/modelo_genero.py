"""Entrena, evalúa y predice géneros musicales a partir de audio local."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from rasgos_audio import N_RASGOS, PARTICIONES, VERSION_RASGOS, extraer_rasgos, leer_metadatos


HERE = Path(__file__).resolve().parent
SEED = 16417


def matriz_por_particion(metadata, source_path):
    groups = defaultdict(list)
    artists = {}
    for song in metadata.values():
        if artists.setdefault(song['artista_id'], song['particion']) != song['particion']:
            raise ValueError('Un artista aparece en más de una partición.')
    used = set()
    samples_into_audio = defaultdict(list)
    with source_path.open(encoding='utf-8') as source:
        for index, line in enumerate(source, start=1):
            feature = json.loads(line)
            song = metadata.get(feature.get('id'))
            if (not song or song['id'] in used or feature.get('version') != VERSION_RASGOS
                    or any(song[col] != feature.get(col) for col in ('genero', 'particion', 'artista_id'))):
                raise ValueError(f'El rasgo {index} no coincide con el catálogo o está duplicado.')
            vector = np.asarray(feature['rasgos'], dtype=np.float32)
            if vector.shape != (N_RASGOS,) or not np.isfinite(vector).all():
                raise ValueError(f'Rasgos inválidos en la línea {index}.')
            used.add(song['id'])
            samples_into_audio[song.get('sha256_audio') or song['id']].append((song, vector))
    duplicates = 0
    for samples in samples_into_audio.values():
        if len({song['particion'] for song, _ in samples}) > 1:
            duplicates += len(samples)
            continue
        duplicates += len(samples) - 1
        song, vector = samples[0]
        groups[song['particion']].append((vector, song['genero'], song['artista_id']))
    classes = sorted({item['genero'] for item in metadata.values()})
    matrices = {}
    for split in PARTICIONES:
        vectors = groups[split]
        coverage = Counter(label for _, label, _ in vectors)
        if lacking := sorted(set(classes) - set(coverage)):
            raise ValueError(f'Faltan audios de {split}: {", ".join(lacking)}.')
        matrices[split] = (np.array([a for a, _, _ in vectors]), np.array([b for _, b, _ in vectors]),
                            len({artist for _, _, artist in vectors}), dict(sorted(coverage.items())))
    return classes, matrices, duplicates


def entrenar(args):
    metadata = leer_metadatos(args.metadatos)
    classes, matrices, duplicates = matriz_por_particion(metadata, args.rasgos)
    train_x, train_y, _, _ = matrices['entrenamiento']
    validation_x, validation_y, _, _ = matrices['validacion']
    test_x, test_y, _, _ = matrices['prueba']

    models = {
        'Regresión logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced')),
        'Extra Trees': ExtraTreesClassifier(n_estimators=240, min_samples_leaf=2, max_features=.55,
                                            class_weight='balanced', random_state=SEED, n_jobs=4),
        'Random Forest': RandomForestClassifier(n_estimators=220, min_samples_leaf=2, max_features='sqrt',
                                                class_weight='balanced', random_state=SEED, n_jobs=4),
        'SVM radial': make_pipeline(StandardScaler(), SVC(C=6, probability=True, class_weight='balanced', random_state=SEED)),
    }
    selection = {}
    with threadpool_limits(limits=1):
        for label, model in models.items():
            model.fit(train_x, train_y)
            pred = model.predict(validation_x)
            selection[label] = f1_score(validation_y, pred, labels=classes, average='macro', zero_division=0)
        best = max(selection, key=selection.get)
        model = models[best]
        pred = model.predict(test_x)
        scores = model.predict_proba(test_x)
        scores[np.arange(len(pred)), np.searchsorted(model.classes_, pred)] = np.inf
        ranked = model.classes_[np.argsort(-scores, axis=1)[:, :3]]

    report = {
        'modelo_elegido_por_validacion': best, 'rasgos': VERSION_RASGOS,
        'generos': classes, 'canciones_disponibles': len(metadata),
        'audios_identicos_descartados': duplicates,
        'por_particion': {split: {'audios': len(y), 'artistas': artists, 'por_genero': coverage}
                          for split, (_, y, artists, coverage) in matrices.items()},
        'f1_macro_validacion_por_modelo': selection,
        'prueba': {'exactitud': accuracy_score(test_y, pred),
                    'f1_macro': f1_score(test_y, pred, labels=classes, average='macro', zero_division=0),
                    'acierto_top_3': float(np.mean(np.any(ranked == test_y[:, None], axis=1))),
                    'aciertos': int(np.sum(test_y == pred)), 'pistas': len(test_y),
                    'matriz_confusion': confusion_matrix(test_y, pred, labels=classes).tolist(),
                    'orden_matriz': classes, 'filas': 'género del catálogo', 'columnas': 'género predicho'},
    }
    args.modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'modelo': model, 'version_rasgos': VERSION_RASGOS, 'nombre': best}, args.modelo, compress=3)
    args.reporte.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {**report['prueba'], 'matriz_confusion': f'Ver {args.reporte}'}


def resultado_genero(orden, clases, probabilidades=None):
    generos = [str(genero) for genero in orden]
    resultado = {'genero_predicho': generos[0], 'otros_generos_probables': generos[1:]}
    if probabilidades is not None:
        por_genero = {str(clase): float(valor) for clase, valor in zip(clases, probabilidades)
                      if np.isfinite(valor) and 0 <= valor <= 1}
        resultado['probabilidades_genero'] = {genero: por_genero[genero] for genero in generos if genero in por_genero}
    return resultado


def predecir(args):
    fitted = joblib.load(args.modelo)
    if fitted.get('version_rasgos') != VERSION_RASGOS:
        raise ValueError('El modelo fue entrenado con otra versión de los rasgos.')
    model = fitted['modelo']
    with threadpool_limits(limits=1):
        vector = extraer_rasgos(str(args.audio))[None, :]
        primary = str(model.predict(vector)[0])
        scores = model.predict_proba(vector)[0]
    alternatives = [str(model.classes_[i]) for i in np.argsort(-scores) if model.classes_[i] != primary]
    return resultado_genero([primary, *alternatives[:2]], model.classes_, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('entrenar', help='Comparar cuatro modelos usando validación y medir el elegido en prueba.')
    train.add_argument('--rasgos', type=Path, required=True)
    train.add_argument('--metadatos', type=Path, default=HERE / 'metadatos_entrenamiento.csv')
    train.add_argument('--modelo', type=Path, default=HERE / 'genero_20_clases.joblib')
    train.add_argument('--reporte', type=Path, default=HERE / 'evaluacion_genero.json')
    predict = commands.add_parser('predecir', help='Predecir género con un archivo MP3 o WAV.')
    predict.add_argument('audio', type=Path)
    predict.add_argument('--modelo', type=Path, default=HERE / 'genero_20_clases.joblib')
    args = parser.parse_args()
    try:
        result = entrenar(args) if args.command == 'entrenar' else predecir(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
