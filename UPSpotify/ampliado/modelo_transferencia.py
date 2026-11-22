"""Ajusta y prueba el clasificador de UPSpotify sobre rasgos musicales Discogs-EffNet."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler, normalize
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from modelo_genero import resultado_genero
from rasgos_audio import PARTICIONES, leer_metadatos
from representacion_discogs import (
    N_RASGOS_DISCOGS, N_VECTOR_DISCOGS, VERSION_DISCOGS, crear_extractor,
)


HERE = Path(__file__).resolve().parent


def representar(vectors, kind):
    if kind == 'embedding':
        return vectors[:, :N_RASGOS_DISCOGS]
    activations = np.clip(vectors[:, N_RASGOS_DISCOGS:], 1e-5, 1 - 1e-5)
    styles = np.log(activations) - np.log1p(-activations)
    if kind == 'estilos':
        return styles
    if kind == 'mixto':
        return np.concatenate((vectors[:, :N_RASGOS_DISCOGS], styles), axis=1)
    if kind == 'mixto_normalizado':
        embeddings = normalize(vectors[:, :N_RASGOS_DISCOGS])
        return np.concatenate((embeddings, .65 * normalize(styles)), axis=1)
    raise ValueError('Representación del modelo desconocida.')


def _orden_y_probabilidades(model, features):
    top = model.predict(features)
    probabilities = model.predict_proba(features) if hasattr(model, 'predict_proba') else None
    scores = probabilities.copy() if probabilities is not None else model.decision_function(features)
    class_index = {label: i for i, label in enumerate(model.classes_)}
    scores[np.arange(len(top)), [class_index[label] for label in top]] = np.inf
    ranks = model.classes_[np.argsort(-scores, axis=1, kind='stable')[:, :3]]
    return ranks, probabilities


def ordenar_predicciones(model, features):
    return _orden_y_probabilidades(model, features)[0]


def cargar_predictor(fitted):
    if fitted.get('version_discogs') != VERSION_DISCOGS:
        raise ValueError('Los vectores del modelo no corresponden a esta versión del extractor.')
    extractor = crear_extractor()
    model, kind = fitted['modelo'], fitted['representacion']

    def predecir_audio(audio):
        with threadpool_limits(limits=1):
            embedding, styles = extractor.extraer(audio)
            vector = np.concatenate((embedding, styles))[None, :]
            ranked, probabilities = _orden_y_probabilidades(model, representar(vector, kind))
        return resultado_genero(ranked[0], model.classes_, probabilities[0] if probabilities is not None else None)

    return predecir_audio


def leer_muestra(metadata, old_path, vector_path):
    artist_partition = {}
    for row in metadata.values():
        if artist_partition.setdefault(row['artista_id'], row['particion']) != row['particion']:
            raise ValueError('Un artista está presente en dos particiones.')
    old = defaultdict(list)
    unique = set()
    with old_path.open(encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            track = record['id']
            row = metadata.get(track)
            if row is None or track in unique or any(row[k] != record[k] for k in ('genero', 'particion', 'artista_id')):
                raise ValueError('La muestra base está duplicada o no coincide con el catálogo.')
            unique.add(track)
            old[row.get('sha256_audio') or track].append(record)
    comparable = {}
    for group in old.values():
        if len({record['particion'] for record in group}) == 1:
            record = group[0]
            comparable[record['id']] = record
    with np.load(vector_path, allow_pickle=False) as source:
        if source['version'].item() != VERSION_DISCOGS:
            raise ValueError('Los vectores se extrajeron con otra versión de Discogs-EffNet.')
        x = source['vectores']
        ids = source['ids'].tolist()
        if (x.shape != (len(ids), N_VECTOR_DISCOGS) or not np.isfinite(x).all()
                or len(ids) != len(set(ids)) or not set(ids) <= set(metadata)):
            raise ValueError('Los vectores tienen IDs duplicados, desconocidos o dimensiones inválidas.')
        groups = defaultdict(list)
        audio_digests = set(old)
        for track, vector in zip(ids, x):
            if ref := comparable.get(track):
                groups[ref['particion']].append((track, vector, ref['rasgos'], ref['genero'], ref['artista_id']))
            elif track not in unique:
                row = metadata[track]
                if row['particion'] != 'entrenamiento':
                    raise ValueError('Los audios adicionales deben pertenecer al entrenamiento.')
                audio = row.get('sha256_audio') or track
                if audio not in audio_digests:
                    groups['entrenamiento'].append((track, vector, None, row['genero'], row['artista_id']))
                    audio_digests.add(audio)
    classes = sorted({record['genero'] for record in comparable.values()})
    splits = {}
    for split in PARTICIONES:
        rows = groups[split]
        coverage = Counter(row[3] for row in rows)
        if set(coverage) != set(classes):
            raise ValueError(f'Faltan géneros en {split}: {sorted(set(classes)-set(coverage))}.')
        ids, vectors, base, labels, artists = zip(*rows)
        splits[split] = {'ids': list(ids), 'x': np.asarray(vectors),
                         'base': np.asarray(base, dtype=np.float32) if split == 'prueba' else None,
                         'y': np.asarray(labels), 'artistas': len(set(artists)), 'por_genero': dict(sorted(coverage.items()))}
    return classes, splits, Counter(record['particion'] for record in comparable.values())


def clasificador_logistico(c):
    return LogisticRegression(C=c, max_iter=1800, class_weight='balanced')


def evaluar(model, features, labels, classes):
    ranks = ordenar_predicciones(model, features)
    predicted = ranks[:, 0]
    return {'pistas': len(labels), 'aciertos': int(np.sum(labels == predicted)),
            'exactitud': accuracy_score(labels, predicted),
            'exactitud_balanceada': balanced_accuracy_score(labels, predicted),
            'f1_macro': f1_score(labels, predicted, labels=classes, average='macro', zero_division=0),
            'acierto_top_3': float(np.mean(np.any(ranks == labels[:, None], axis=1))),
            'matriz_confusion': confusion_matrix(labels, predicted, labels=classes).tolist()}


def entrenar(args):
    classes, splits, initial_counts = leer_muestra(leer_metadatos(args.metadatos), args.rasgos_base, args.vectores)
    train, valid, test = (splits[split] for split in PARTICIONES)
    candidates = {
        'Embedding · regresión normalizada': ('embedding', make_pipeline(Normalizer(), clasificador_logistico(30))),
        'Embedding · regresión estandarizada': ('embedding', make_pipeline(StandardScaler(), clasificador_logistico(.1))),
        'Embedding · SVM radial': ('embedding', make_pipeline(StandardScaler(), SVC(C=4, class_weight='balanced'))),
        'Embedding · vecinos por coseno': ('embedding', KNeighborsClassifier(n_neighbors=15, weights='distance', metric='cosine')),
        'Estilos · regresión logística': ('estilos', make_pipeline(StandardScaler(), clasificador_logistico(.15))),
        'Estilos · SVM radial': ('estilos', make_pipeline(StandardScaler(), SVC(C=5, class_weight='balanced'))),
        'Combinado · regresión logística': ('mixto', make_pipeline(StandardScaler(), clasificador_logistico(.1))),
        'Combinado · regresión normalizada': ('mixto_normalizado', make_pipeline(Normalizer(), clasificador_logistico(30))),
        'Combinado · Ridge': ('mixto', make_pipeline(StandardScaler(), RidgeClassifier(alpha=350, class_weight='balanced'))),
        'Combinado · SVM radial': ('mixto', make_pipeline(StandardScaler(), SVC(C=4, class_weight='balanced'))),
    }
    previous_name = 'Discogs · muestra anterior'
    if args.candidato_previo:
        previous = joblib.load(args.candidato_previo)
        if previous.get('version_discogs') != VERSION_DISCOGS:
            raise ValueError('La versión del candidato previo es incompatible.')
        candidates[previous_name] = (previous['representacion'], previous['modelo'])
    shortlist = {}
    with threadpool_limits(limits=1):
        for name, (kind, model) in candidates.items():
            if name != previous_name:
                model.fit(representar(train['x'], kind), train['y'])
            pred = model.predict(representar(valid['x'], kind))
            shortlist[name] = {'f1_macro': f1_score(valid['y'], pred, labels=classes, average='macro', zero_division=0),
                               'exactitud': accuracy_score(valid['y'], pred)}
        chosen = max(shortlist, key=lambda name: (shortlist[name]['f1_macro'], shortlist[name]['exactitud']))
        kind, model = candidates[chosen]
        baseline = joblib.load(args.modelo_base)['modelo']
        base_result = evaluar(baseline, test['base'], test['y'], classes)
        result = evaluar(model, representar(test['x'], kind), test['y'], classes)
    report = {
        'modelo_elegido_por_validacion': chosen, 'version_discogs': VERSION_DISCOGS,
        'generos': classes, 'particiones_por_artista': True,
        'audios_entrenamiento_del_modelo_elegido': initial_counts['entrenamiento'] if chosen == previous_name else len(train['y']),
        'seleccion_sin_usar_prueba': shortlist,
        'particiones': {split: {'disponibles_antes': initial_counts[split], 'analizadas': len(group['y']),
                                'artistas': group['artistas'], 'por_genero': group['por_genero']}
                         for split, group in splits.items()},
        'ids_prueba_comparables': test['ids'],
        'base_misma_prueba': base_result, 'discogs_misma_prueba': result,
        'orden_matrices': classes,
    }
    joblib.dump({'modelo': model, 'representacion': kind, 'version_discogs': VERSION_DISCOGS, 'nombre': chosen},
                args.modelo, compress=3)
    args.reporte.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'modelo': chosen, 'pistas_prueba': result['pistas'], 'exactitud_anterior': base_result['exactitud'],
            'exactitud_nueva': result['exactitud'], 'f1_anterior': base_result['f1_macro'],
            'f1_nuevo': result['f1_macro'], 'top_3_nuevo': result['acierto_top_3']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='modo', required=True)
    fit = modes.add_parser('entrenar')
    fit.add_argument('--metadatos', type=Path, default=HERE / 'metadatos_entrenamiento.csv')
    fit.add_argument('--rasgos-base', type=Path, default=HERE / 'rasgos_modelo.jsonl')
    fit.add_argument('--modelo-base', type=Path, default=HERE / 'genero_20_clases.joblib')
    fit.add_argument('--candidato-previo', type=Path, help='Incluye un clasificador Discogs ya entrenado en la selección por validación.')
    fit.add_argument('--vectores', type=Path, default=HERE / 'vectores_discogs.npz')
    fit.add_argument('--modelo', type=Path, default=HERE / 'genero_transferencia.joblib')
    fit.add_argument('--reporte', type=Path, default=HERE / 'evaluacion_transferencia.json')
    infer = modes.add_parser('predecir')
    infer.add_argument('audio', type=Path)
    infer.add_argument('--modelo', type=Path, default=HERE / 'genero_transferencia.joblib')
    args = parser.parse_args()
    try:
        result = entrenar(args) if args.modo == 'entrenar' else cargar_predictor(joblib.load(args.modelo))(str(args.audio))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
