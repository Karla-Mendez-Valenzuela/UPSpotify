# Informe del Proyecto 1 de UPSpotify

Universidad Politécnica Salesiana, Ecuador.

Karla Marcela Méndez Valenzuela, Carlos Alejandro Coronel Quilachamim, Santiago David Brito Vega, Christian Isac Hidalgo Murillo y Mario Alexander Salazar Serna.

El informe usa la plantilla Springer LNCS. Explica cómo se reunieron las 20.079 canciones, cómo se incorporaron portadas y letras, cómo funcionan los buscadores y cómo se publicó la aplicación en Ubuntu con dominio propio. Incluye las métricas de los modelos de género sobre las mismas pistas de prueba. [Informe en PDF](UPSpotify-LNCS.pdf) · [Fuente principal en LaTeX](main.tex) · [Proyecto en Overleaf](https://es.overleaf.com/project/6b033269dfe4b41d9406870d)

La presentación de la defensa muestra cómo funcionan la búsqueda por audio y los vectores de Qwen. La última parada incluye una prueba de resultados y recomendaciones. [Presentación en Prezi](https://prezi.com/p/aoigc_wuvc_t/upspotify--de-la-frase-a-la-cancion/)

## Datos y programas

- Los metadatos provienen de las fichas de iTunes para Ecuador. Una segunda versión incorpora las letras y los fragmentos disponibles. [Catálogo sin letras](../UPSpotify/catalogo_inicial_sin_letras.csv) · [Catálogo que carga la aplicación](../UPSpotify/catalogo_artistas_conocidos.csv)
- El repertorio de artistas sirvió para consultar las fichas y seleccionar las canciones del catálogo. [Repertorio de artistas](../UPSpotify/ampliado/artistas_expansion.tsv) · [Adquisición de fichas](../UPSpotify/ampliado/obtener_catalogo_conocido.py) · [Selección de canciones](../UPSpotify/ampliado/ampliar_catalogo_conocido.py)
- Las letras se buscaron por título e intérprete. Cuando correspondía se guardó un fragmento. Los textos del CSV de trabajo se incorporaron por identificador de pista. [Extracción de letras y fragmentos](../UPSpotify/ampliado/extraer_letras.py) · [Consulta a lyrics.ovh](../UPSpotify/ampliado/rellenar_letras_ovh.py) · [Importación de textos](../UPSpotify/ampliado/importar_letras.py)

## Pruebas en la interfaz

Para repetir el ejemplo de la guía del proyecto, se busca «Vivo por amarte» con TF-IDF y se pulsa **Escuchar** en la segunda fila. La lista principal tiene diez resultados y el reproductor muestra tres recomendaciones que quedan fuera de ella. [Captura de los diez resultados](figuras/vivo-por-amarte-resultados.png) · [Captura de las tres recomendaciones](figuras/vivo-por-amarte-segunda.png)

La consulta *Enter Sandman Metallica* con TF-IDF mostró la pista esperada y sus tres canciones similares. En la segunda prueba, se cargó un WAV en inglés. La pantalla mostró el texto reconocido por Whisper y Qwen situó *The Unforgiven* en primer lugar. [Captura de la búsqueda](figuras/web-busqueda.png) · [Captura del WAV cargado](figuras/web-audio.png)

En la prueba de clasificación se cargó una pista de MTG-Jamendo etiquetada como Country. Los registros documentan el despliegue en Ubuntu, la configuración del dominio y las mediciones de búsqueda. [Captura de la predicción](figuras/web-genero.png) · [Registros DNS en IONOS](figuras/dns-ionos.jpg) · [Registro del despliegue](pruebas/despliegue-dominio.json) · [Comparación de búsquedas](pruebas/comparacion-dominio.json)

## Cómo repetir las pruebas

Los comandos se ejecutan desde la raíz del repositorio mientras el servidor está activo, con el catálogo, Ollama y Whisper preparados. El verificador hace una solicitud de calentamiento y mide cinco por consulta y método. [Preparación de la aplicación](../README.md#cómo-abrir-el-proyecto-en-tu-equipo)

```powershell
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo coseno
python UPSpotify/ampliado/verificar_busqueda.py --url http://127.0.0.1:8765 --metodo llm
```

La prueba de audio en Windows genera un WAV con voz sintética y lo envía al buscador. El archivo empieza con cien segundos de tono para comprobar que se analice la voz situada más adelante.

```powershell
Push-Location informe/pruebas
.\generar_audio_prueba.ps1
python verificar_audio.py --url http://127.0.0.1:8765 --salida audio-nuevo.json
Pop-Location
```

Los tiempos medidos y las transcripciones de otra ejecución pueden variar. [Registros de las pruebas del informe](pruebas/)
