"""Prueba Whisper con voz sintética situada después del segundo cien."""

import argparse
import json
import math
from pathlib import Path
import struct
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import wave


def pista_con_intro(voice_path, audio_path):
    with wave.open(str(voice_path), 'rb') as voice:
        channels, sample_width, rate, _, _, _ = voice.getparams()
        if channels != 1 or sample_width != 2:
            raise ValueError('La voz sintética debe estar en PCM mono de 16 bits.')
        word_frames = voice.getnframes()
        data = voice.readframes(word_frames)
    intro = b''.join(struct.pack('<h', int(240 * math.sin(math.tau * 440 * n / rate)))
                     for n in range(rate))
    with wave.open(str(audio_path), 'wb') as audio:
        audio.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        for _ in range(100):
            audio.writeframesraw(intro)
        audio.writeframes(data)
    return 100 + word_frames / rate


def pedir(request):
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--voz', type=Path, default=Path('voz.wav'))
    parser.add_argument('--pista', type=Path, default=Path('voz-con-intro.wav'))
    parser.add_argument('--salida', type=Path, default=Path('audio.json'))
    args = parser.parse_args()
    origin = args.url.rstrip('/')
    duration = pista_con_intro(args.voz, args.pista)
    data = args.pista.read_bytes()
    request = Request(origin + '/api/voz?idioma=en', data=data,
                      headers={'Content-Type': 'audio/wav'})
    start = time.perf_counter()
    result_voice = pedir(request)
    elapsed = time.perf_counter() - start
    results = []
    for method, label in (('coseno', 'TF-IDF'), ('llm', 'Qwen')):
        params = urlencode({'q': result_voice['consulta'], 'origen': 'voz', 'metodo': method})
        result = pedir(origin + '/api/buscar?' + params)
        if method == 'llm':
            assert result['metodo'] == 'llm'
        results_tracks = result['canciones']
        track = result['destacado'] or results_tracks[0]
        assert (track['titulo'], track['artista']) == ('The Unforgiven', 'Metallica')
        ids = {song['id'] for song in results_tracks}
        assert len(ids) == len(results_tracks) == 10
        assert len(track['recomendaciones']) == 3
        assert all(item['id'] not in ids for item in track['recomendaciones'])
        results.append({'metodo': label, 'titulo': track['titulo'], 'artista': track['artista'],
                        'resultados': len(results_tracks), 'similares': len(track['recomendaciones'])})
    report = {
        'origen': 'voz sintética, señal de 440 Hz hasta el segundo 100',
        'duracion_s': round(duration, 2), 'bytes': len(data),
        'inicio_voz_s': 100, 'tiempo_llamada_voz_s': round(elapsed, 2),
        'transcripcion': result_voice['transcripcion'], 'consulta': result_voice['consulta'],
        'resultados': results,
    }
    args.salida.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Búsqueda por archivo de audio en UPSpotify | HTTPS LAN')
    print(f'WAV sintético: {duration:.2f} s; voz desde el segundo 100.')
    print(f'Whisper: {result_voice["transcripcion"]}')
    print(f'Subida y transcripción: {elapsed:.2f} s.')
    print()
    for item in results:
        print(f'{item["metodo"]:6}  #1  {item["titulo"]} — {item["artista"]}')
    print('10 resultados y 3 canciones similares comprobados.')


if __name__ == '__main__':
    main()
