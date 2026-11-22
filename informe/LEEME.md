# Informe del Proyecto 1 de UPSpotify

Karla Marcela Mendez Valenzuela, Universidad Politécnica Salesiana.

El [PDF final](UPSpotify-LNCS.pdf) usa la plantilla Springer LNCS. El archivo principal es [main.tex](main.tex). Para compilarlo en Overleaf, selecciona `main.tex` como documento principal y usa pdfLaTeX. La carpeta incluye la clase `llncs.cls`, el estilo bibliográfico `splncs04.bst`, las referencias y las figuras.

## Catálogos y código

- [Catálogo inicial sin letras](../UPSpotify/catalogo_inicial_sin_letras.csv) y [catálogo activo con las letras disponibles](../UPSpotify/catalogo_artistas_conocidos.csv).
- [Adquisición de fichas](../UPSpotify/ampliado/obtener_catalogo_conocido.py), [ampliación y selección](../UPSpotify/ampliado/ampliar_catalogo_conocido.py) y [repertorio de artistas](../UPSpotify/ampliado/artistas_expansion.tsv).
- [Extracción desde fuentes](../UPSpotify/ampliado/extraer_letras.py), [consulta a lyrics.ovh](../UPSpotify/ampliado/rellenar_letras_ovh.py) e [importación por identificador](../UPSpotify/ampliado/importar_letras.py).
- [Búsqueda y recomendaciones](../UPSpotify/ampliado/servidor.py), [índice de Qwen](../UPSpotify/ampliado/busqueda_embeddings.py), [reconocimiento de audio](../UPSpotify/ampliado/busqueda_voz.py) y [evaluación de género](../UPSpotify/ampliado/evaluacion_avanzada.json).

## Repetir las pruebas

Desde la raíz del repositorio, se puede probar la adquisición en pequeño con una salida independiente.

```powershell
python UPSpotify/ampliado/obtener_catalogo_conocido.py --artista Metallica --directorio tmp/prueba-apple
python UPSpotify/ampliado/ampliar_catalogo_conocido.py --directorio tmp/prueba-apple --total 1470
```

Para la búsqueda, inicia el servidor con el catálogo activo y con Ollama y Whisper preparados según el [README](../README.md). En otro terminal ejecuta el verificador. Cada caso se ejecuta una vez de calentamiento y cinco veces para medir.

```powershell
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo coseno
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo llm
```

La prueba de voz usa un WAV sintético generado en Windows. El script antepone cien segundos de tono y envía el archivo resultante a la aplicación.

```powershell
Push-Location informe/pruebas
.\generar_audio_prueba.ps1
python verificar_audio.py --url http://127.0.0.1:8765 --salida audio-nuevo.json
Pop-Location
```

Las salidas que respaldan el informe están en [pruebas](pruebas/). Las figuras reproducen líneas de los registros de terminal. Los archivos generados localmente por otra ejecución pueden presentar tiempos y transcripciones distintos.
