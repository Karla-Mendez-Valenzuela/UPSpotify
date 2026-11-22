"""Compacta los registros del verificador de UPSpotify."""

import json
from pathlib import Path


folder = Path(__file__).resolve().parent
tfidf = json.loads((folder / 'tfidf.json').read_text(encoding='utf-8'))
qwen = json.loads((folder / 'qwen.json').read_text(encoding='utf-8'))
print('Búsqueda textual en UPSpotify | HTTPS en la red local')
print('Mediana en ms; cinco solicitudes medidas por consulta y método.')
print()
print(f'{"Consulta":<26} {"TF-IDF":>8} {"Qwen":>8} {"10 + 3":>8}')
print('-' * 53)
for left, right in zip(tfidf['casos'], qwen['casos'], strict=True):
    query = left['consulta']
    assert query == right['consulta']
    for case in (left, right):
        assert case['resultados_distintos'] == 10
        assert case['recomendaciones_por_resultado'] == 3
        assert case['recomendaciones_en_top_10'] == 0
        assert case['ejecuciones'] == 5
    a = left['latencia_mediana_ms_local']
    b = right['latencia_mediana_ms_local']
    print(f'{query:<26} {a:>8.1f} {b:>8.1f} {"OK":>8}')
print()
print('Las tres canciones similares quedan fuera del top 10.')
print('Esta prueba verifica el funcionamiento y mide latencia.')
