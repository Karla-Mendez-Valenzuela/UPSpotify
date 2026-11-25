# Informe del Proyecto 1 de UPSpotify

Karla Marcela Mendez Valenzuela, Universidad Politécnica Salesiana.

El informe usa la plantilla Springer LNCS. Explica cómo se reunieron las 20.079 canciones, cómo se incorporaron portadas y letras, cómo funcionan los buscadores y cómo se publicó la aplicación en Ubuntu con dominio propio. Incluye las métricas de los modelos de género sobre las mismas pistas de prueba. [Informe en PDF](UPSpotify-LNCS.pdf) · [Fuente principal en LaTeX](main.tex) · [Proyecto en Overleaf](https://es.overleaf.com/project/6b033269dfe4b41d9406870d)

## Datos y programas

- Reuní los metadatos a partir de las fichas de iTunes para Ecuador y guardé una segunda versión con el texto de las letras. [Catálogo sin letras](../UPSpotify/catalogo_inicial_sin_letras.csv) · [Catálogo que carga la aplicación](../UPSpotify/catalogo_artistas_conocidos.csv)
- Preparé un repertorio de artistas para consultar sus fichas y seleccionar las canciones que entrarían en el catálogo. [Repertorio de artistas](../UPSpotify/ampliado/artistas_expansion.tsv) · [Adquisición de fichas](../UPSpotify/ampliado/obtener_catalogo_conocido.py) · [Selección de canciones](../UPSpotify/ampliado/ampliar_catalogo_conocido.py)
- Busqué las letras por título e intérprete, guardé el fragmento cuando correspondía e incorporé los textos del catálogo de trabajo por identificador. [Extracción de letras y fragmentos](../UPSpotify/ampliado/extraer_letras.py) · [Consulta a lyrics.ovh](../UPSpotify/ampliado/rellenar_letras_ovh.py) · [Importación de textos](../UPSpotify/ampliado/importar_letras.py)

## Pruebas en la interfaz

Con TF-IDF busqué *Enter Sandman Metallica* y comprobé que la página mostrara el primer resultado y sus tres canciones similares. Luego subí un WAV, seleccioné inglés y elegí Qwen. La pantalla mostró el texto reconocido por Whisper y *The Unforgiven* quedó primero. [Captura de la búsqueda](figuras/web-busqueda.png) · [Captura del WAV cargado](figuras/web-audio.png)

El sitio publicado también se probó con una pista de MTG-Jamendo etiquetada como Country. Las pruebas del dominio registran la máquina virtual, la resolución DNS y la validación externa de HTTPS. [Captura de la predicción](figuras/web-genero.png) · [Registros DNS en IONOS](figuras/dns-ionos.jpg) · [Pruebas del despliegue](pruebas/despliegue-dominio.json) · [Comparación de búsquedas](pruebas/comparacion-dominio.json)

## Cómo repetir las pruebas

Inicia el servidor con el catálogo activo y con Ollama y Whisper preparados. Los comandos siguientes se ejecutan desde la raíz del repositorio en otro terminal. El verificador hace una solicitud de calentamiento y mide cinco por consulta y método. [Preparación de la aplicación](../README.md#cómo-abrir-el-proyecto-en-tu-equipo)

```powershell
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo coseno
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo llm
```

Para repetir la carga de audio en Windows, genera el WAV con voz sintética y envíalo a la aplicación. La prueba antepone cien segundos de tono para comprobar que el buscador use voz situada más adelante en el archivo.

```powershell
Push-Location informe/pruebas
.\generar_audio_prueba.ps1
python verificar_audio.py --url http://127.0.0.1:8765 --salida audio-nuevo.json
Pop-Location
```

Los tiempos medidos y las transcripciones de otra ejecución pueden variar. [Registros de las pruebas del informe](pruebas/)
