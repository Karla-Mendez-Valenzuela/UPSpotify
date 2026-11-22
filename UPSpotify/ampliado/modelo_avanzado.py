"""Compara MAEST y EffNet con el clasificador anterior de UPSpotify."""

import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler, normalize
from threadpoolctl import threadpool_limits

from construir_dataset import GENEROS
from modelo_genero import resultado_genero
from modelo_transferencia import leer_muestra, representar
from rasgos_audio import PARTICIONES, leer_metadatos
from representacion_discogs import VERSION_DISCOGS, crear_extractor as iniciar_effnet


HERE = Path(__file__).resolve().parent
VERSION_AVANZADO = 'upspotify-maest-effnet-1'


def features(effnet, maest, kind):
    if kind in ('embedding', 'estilos', 'mixto', 'mixto_normalizado'):
        return representar(effnet, kind)
    if kind == 'maest_crudo':
        return maest
    blocks = [normalize(block) for block in np.split(maest, 3, axis=1)]
    mt = normalize(np.concatenate(blocks, axis=1))
    if kind == 'maest':
        return mt
    if kind == 'fusion':
        return np.concatenate((normalize(representar(effnet, 'mixto_normalizado')), mt), axis=1)
    raise ValueError('Representación musical desconocida.')


def probabilidad(parts, effnet, maest):
    scores = None
    for kind, model, weight in parts:
        classes = model.classes_
        prediction = model.predict_proba(features(effnet, maest, kind))
        scores = weight * prediction if scores is None else scores + weight * prediction
    return classes, scores


def ordenar(parts, effnet, maest):
    labels, prediction = probabilidad(parts, effnet, maest)
    return labels[np.argsort(-prediction, axis=1, kind='stable')[:, :3]]


def cargar_predictor(fitted):
    if fitted.get('version_avanzado') != VERSION_AVANZADO or fitted.get('version_discogs') != VERSION_DISCOGS:
        raise ValueError('El clasificador no corresponde a esta versión de UPSpotify.')
    parts = fitted['clasificadores']
    need_effnet = any(not kind.startswith('maest') for kind, _, _ in parts)
    need_maest = any(kind.startswith('maest') or kind == 'fusion' for kind, _, _ in parts)
    effnet_extractor = iniciar_effnet() if need_effnet else None
    maest_vector = None
    if need_maest:
        from representacion_maest import VERSION_MAEST, vector_maest
        if fitted.get('version_maest') != VERSION_MAEST:
            raise ValueError('La versión de MAEST es incompatible.')
        maest_vector = vector_maest

    def inferir(audio):
        with threadpool_limits(limits=1):
            ev = mv = None
            if effnet_extractor:
                vectors = effnet_extractor.extraer(audio)
                ev = np.concatenate(vectors)[None, :]
            if maest_vector:
                if hasattr(audio, 'seek'):
                    audio.seek(0)
                mv = maest_vector(audio)[None, :]
            classes, predictions = probabilidad(parts, ev, mv)
            scores = predictions[0]
            ranked = classes[np.argsort(-scores, kind='stable')[:3]]
        return resultado_genero(ranked, classes, scores)

    return inferir


def evaluar(ranks, labels, classes):
    initial = ranks[:, 0]
    return {'pistas': len(labels), 'exactitud': accuracy_score(labels, initial),
            'aciertos': int(np.sum(initial == labels)),
            'f1_macro': f1_score(labels, initial, labels=classes, average='macro', zero_division=0),
            'acierto_top_3': float(np.mean(np.any(ranks == labels[:, None], axis=1))),
            'matriz_confusion': confusion_matrix(labels, initial, labels=classes).tolist()}


def acuerdo_nativo(ranks, test, metadata):
    allowed = []
    for track, primary in zip(test['ids'], test['y']):
        tags = set(metadata[track]['etiquetas_originales'].split('|'))
        allowed.append({primary} | {name for name, native in GENEROS.items() if tags & native})
    return {'pistas_con_mas_de_un_genero': sum(len(choices) > 1 for choices in allowed),
            'top_1': float(np.mean([result[0] in choices for result, choices in zip(ranks, allowed)])),
            'top_3': float(np.mean([bool(set(result) & choices) for result, choices in zip(ranks, allowed)]))}


def cargar_datos(args):
    from representacion_maest import N_VECTOR_MAEST, VERSION_MAEST

    metadata = leer_metadatos(args.metadatos)
    classes, splits, _ = leer_muestra(metadata, args.rasgos_base, args.vectores_effnet)
    with np.load(args.vectores_maest, allow_pickle=False) as data:
        ids = data['ids'].tolist()
        vectors = data['vectores']
        if (data['version'].item() != VERSION_MAEST or vectors.shape != (len(ids), N_VECTOR_MAEST)
                or len(set(ids)) != len(ids) or not np.isfinite(vectors).all()):
            raise ValueError('Los rasgos MAEST no corresponden a esta versión.')
    map_maest = dict(zip(ids, vectors))
    previous_report = json.loads(args.evaluacion_previa.read_text(encoding='utf-8'))
    if splits['prueba']['ids'] != previous_report['ids_prueba_comparables']:
        raise ValueError('La prueba no coincide exactamente con las 231 canciones del informe de EffNet.')
    full_effnet_train = splits['entrenamiento'].copy()
    for split in PARTICIONES:
        group = splits[split]
        indices = np.array([i for i, track in enumerate(group['ids']) if track in map_maest])
        if not len(indices) or (split != 'entrenamiento' and len(indices) != len(group['ids'])):
            raise ValueError(f'Faltan vectores MAEST para {split}.')
        group['ids'] = [group['ids'][i] for i in indices]
        group['x'] = group['x'][indices]
        group['y'] = group['y'][indices]
        group['maest'] = np.stack([map_maest[track] for track in group['ids']])
        group['artistas'] = len({metadata[track]['artista_id'] for track in group['ids']})
        group['por_genero'] = dict(sorted(Counter(group['y']).items()))
    return metadata, classes, splits, full_effnet_train, VERSION_MAEST


def etiquetas_suaves(train, metadata, extra):
    indices, labels, weights = [], [], []
    for i, track in enumerate(train['ids']):
        primary = str(train['y'][i])
        native = set(metadata[track]['etiquetas_originales'].split('|'))
        other = [name for name, tags in GENEROS.items() if name != primary and tags & native]
        indices.append(i)
        labels.append(primary)
        weights.append(1 - extra if other else 1)
        for label in other:
            indices.append(i)
            labels.append(label)
            weights.append(extra / len(other))
    return np.asarray(indices), np.asarray(labels), np.asarray(weights)


def ajustar(train, metadata, kind, reg, scale=False, smooth=0.0):
    x = features(train['x'], train['maest'], kind)
    logistic = LogisticRegression(C=reg, max_iter=1500, class_weight='balanced')
    model = make_pipeline(StandardScaler() if scale else Normalizer(), logistic)
    if smooth:
        indices, labels, weights = etiquetas_suaves(train, metadata, smooth)
        model.fit(x[indices], labels, logisticregression__sample_weight=weights)
    else:
        model.fit(x, train['y'])
    return [(kind, model, 1.)]


def ponderar_artistas(train, metadata, kind):
    artists = [metadata[track]['artista_id'] for track in train['ids']]
    counts = Counter(artists)
    weights = np.array([1 / np.sqrt(counts[artist]) for artist in artists])
    for label in set(train['y']):
        group = train['y'] == label
        weights[group] /= weights[group].sum()
    weights *= len(weights) / weights.sum()
    model = make_pipeline(Normalizer(), LogisticRegression(C=3, max_iter=1500))
    model.fit(features(train['x'], None, kind), train['y'], logisticregression__sample_weight=weights)
    return [(kind, model, 1.)]


def entrenar(args):
    metadata, classes, splits, full_effnet_train, version_maest = cargar_datos(args)
    train, valid, test = (splits[split] for split in PARTICIONES)
    prior = joblib.load(args.modelo_previo)
    if prior.get('version_discogs') != VERSION_DISCOGS:
        raise ValueError('El modelo previo de comparación es incompatible.')
    old_kind = prior['representacion']
    baseline = [(old_kind, prior['modelo'], 1.)]
    candidates = {'EffNet anterior': baseline}
    specs = (
        ('MAEST · regresión L2 más regularizada', 'maest', 3, False, 0),
        ('MAEST · regresión L2', 'maest', 15, False, 0),
        ('MAEST · regresión estandarizada', 'maest_crudo', .06, True, 0),
        ('MAEST · etiquetas complementarias', 'maest', 15, False, .20),
        ('MAEST + EffNet · regresión L2', 'fusion', 18, False, 0),
        ('MAEST + EffNet · regresión L2 más regularizada', 'fusion', 3, False, 0),
        ('MAEST + EffNet · etiquetas complementarias', 'fusion', 18, False, .20),
        ('EffNet · etiquetas complementarias', old_kind, 25, False, .20),
    )
    with threadpool_limits(limits=3):
        candidates['EffNet · ponderación por artista'] = ponderar_artistas(full_effnet_train, metadata, old_kind)
        for name, kind, reg, scale, smooth in specs:
            candidates[name] = ajustar(train, metadata, kind, reg, scale, smooth)
            print(f'Validación preparada: {name}', flush=True)
        def validacion(parts):
            rankings = ordenar(parts, valid['x'], valid['maest'])
            stats = evaluar(rankings, valid['y'], classes)
            return {key: stats[key] for key in ('exactitud', 'f1_macro', 'acierto_top_3')}

        evaluated = {name: validacion(parts) for name, parts in candidates.items()}
        maest_names = [name for name in candidates if name.startswith('MAEST ·')]
        best_maest = max(maest_names, key=lambda name: evaluated[name]['f1_macro'])
        for weight in (.35, .60):
            name = f'Ensamble MAEST {weight:.0%} + EffNet anterior'
            candidates[name] = [(kind, model, weight) for kind, model, _ in candidates[best_maest]] + [
                (kind, model, 1 - weight) for kind, model, _ in baseline
            ]
            evaluated[name] = validacion(candidates[name])
        selected = max(candidates, key=lambda name: (evaluated[name]['f1_macro'], evaluated[name]['exactitud']))
        before_ranks = ordenar(baseline, test['x'], test['maest'])
        selected_ranks = ordenar(candidates[selected], test['x'], test['maest'])
        transformer_ranks = ordenar(candidates[best_maest], test['x'], test['maest'])
        before = evaluar(before_ranks, test['y'], classes)
        after = evaluar(selected_ranks, test['y'], classes)
        transformer = evaluar(transformer_ranks, test['y'], classes)
    unchanged = (before_ranks[:, 0] == test['y'])
    reclassified = (selected_ranks[:, 0] == test['y'])
    gains = int(np.sum(~unchanged & reclassified))
    losses = int(np.sum(unchanged & ~reclassified))
    result = {
        'familia_transformer': 'MAEST Discogs 5 segundos', 'modelo_elegido_por_validacion': selected,
        'mejor_maest_individual_por_validacion': best_maest, 'version_maest': version_maest,
        'particiones': {split: {'pistas': len(group['ids']), 'artistas': group['artistas'],
                                'por_genero': group['por_genero']} for split, group in splits.items()},
        'validacion': evaluated, 'orden_matrices': classes, 'ids_prueba_comparables': test['ids'],
        'effnet_anterior_misma_prueba': before, 'seleccionado_misma_prueba': after,
        'maest_individual_misma_prueba': transformer,
        'acuerdo_suplementario_etiquetas_originales': {
            'anterior': acuerdo_nativo(before_ranks, test, metadata),
            'seleccionado': acuerdo_nativo(selected_ranks, test, metadata),
            'nota': 'Acepta cualquier etiqueta original compatible. No sustituye el acierto estricto del género principal.',
        },
        'cambios_acierto_emparejados': {'ganadas': gains, 'perdidas': losses,
                                       'p_binomial_bilateral': binomtest(gains, gains + losses).pvalue if gains + losses else 1.},
        'nota': 'El ajuste, la selección y la prueba se separan por artista; la muestra de prueba se reutilizó para comparar versiones.',
        'entrenamiento_effnet_disponible': len(full_effnet_train['y']),
    }
    if selected != 'EffNet anterior':
        weights = {'version_avanzado': VERSION_AVANZADO, 'version_maest': version_maest,
                   'version_discogs': VERSION_DISCOGS, 'nombre': selected, 'clasificadores': candidates[selected]}
        joblib.dump(weights, args.modelo, compress=3)
    args.reporte.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'seleccionado': selected, 'prueba': before['pistas'], 'antes': before['exactitud'],
            'despues': after['exactitud'], 'top_3': after['acierto_top_3'],
            'maest_individual': transformer['exactitud'], 'ganadas': gains, 'perdidas': losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='modo', required=True)
    train = modes.add_parser('entrenar')
    train.add_argument('--vectores-maest', type=Path, default=HERE / 'vectores_maest.npz')
    train.add_argument('--vectores-effnet', type=Path, default=HERE / 'vectores_discogs.npz')
    train.add_argument('--metadatos', type=Path, default=HERE / 'metadatos_entrenamiento.csv')
    train.add_argument('--rasgos-base', type=Path, default=HERE / 'rasgos_modelo.jsonl')
    train.add_argument('--modelo-previo', type=Path, default=HERE / 'genero_transferencia.joblib')
    train.add_argument('--evaluacion-previa', type=Path, default=HERE / 'evaluacion_transferencia.json')
    train.add_argument('--modelo', type=Path, default=HERE / 'genero_avanzado.joblib')
    train.add_argument('--reporte', type=Path, default=HERE / 'evaluacion_avanzada.json')
    predict = modes.add_parser('predecir')
    predict.add_argument('audio', type=Path)
    predict.add_argument('--modelo', type=Path, default=HERE / 'genero_avanzado.joblib')
    args = parser.parse_args()
    try:
        result = entrenar(args) if args.modo == 'entrenar' else cargar_predictor(joblib.load(args.modelo))(str(args.audio))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f'Error: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
