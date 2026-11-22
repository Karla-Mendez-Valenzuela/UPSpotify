# UPSpotify

Desarrollé UPSpotify para buscar entre **20.079 canciones de 387 artistas** por título, intérprete, álbum, género o una frase de la letra. También puedes subir un audio y buscar con las palabras que reconozca Whisper. El reproductor de la página usa Apple Music para las pistas del catálogo principal.

[Informe del Proyecto 1](informe/UPSpotify-LNCS.pdf) · [Guía para repetir las pruebas](informe/LEEME.md)

## Cómo preparé el catálogo

Consulté la API de iTunes para Ecuador con una lista de intérpretes. De cada canción tomé el título, los créditos, el álbum, el género, la portada y el enlace de reproducción. Revisé los registros repetidos y guardé las fichas en un CSV. Los dos catálogos contienen las mismas canciones en el mismo orden. [Catálogo de metadatos](UPSpotify/catalogo_inicial_sin_letras.csv) · [Catálogo que usa la aplicación](UPSpotify/catalogo_artistas_conocidos.csv)

Para incorporar las letras crucé el título y el intérprete con las fuentes disponibles. El programa puede guardar la letra completa o buscar y guardar solo el fragmento indicado. Usé el identificador de la pista para incorporar los textos del CSV de trabajo. También probé una consulta a lyrics.ovh para intentar completar celdas vacías. [Extracción de letras y fragmentos](UPSpotify/ampliado/extraer_letras.py) · [Consulta por título e intérprete](UPSpotify/ampliado/rellenar_letras_ovh.py) · [Importación por identificador](UPSpotify/ampliado/importar_letras.py)

Quedaron **12.260 pistas con texto**. Son 12.209 textos importados, 17 letras completas y 34 fragmentos con procedencia registrada. Cada texto queda en una sola celda del CSV, con sus saltos de línea. En la página, **Letra** abre el texto disponible y **Descargar CSV** entrega el catálogo que está usando el servidor.

## Cómo busco y recomiendo canciones

- **TF-IDF** da más peso a palabras y pares de palabras que ayudan a distinguir una ficha. Busco las frases en un índice de letras. Una coincidencia literal añade un rasgo con peso 2 al cálculo. Los grupos de caracteres permiten sugerir *Mujer Amante* al escribir `mujer amam`.
- **Embeddings con Qwen** representa la consulta y cada ficha con vectores de 512 dimensiones. El texto de la ficha incluye los metadatos y la letra disponible. Preparo los vectores del catálogo antes de iniciar las pruebas para que el servidor solo tenga que generar el de la consulta al buscar.

En los dos métodos calculo la similitud coseno para ordenar hasta diez resultados. Para cada uno busco hasta tres canciones más parecidas y excluyo las diez del listado. El porcentaje del resultado compara la consulta con esa canción. El porcentaje de una sugerencia compara dos canciones. Para ver otras similares, pulsa **Escuchar** en la pista que quieras y revisa el bloque debajo del reproductor. [Diagrama y pseudocódigo](UPSpotify/ampliado/METODOLOGIA_UPSpotify.md)

## Publicación en Ubuntu y pruebas en la página

Copié al servidor Ubuntu la aplicación en Python, la interfaz web, el catálogo y el modelo de género. Preparé el índice de Qwen, instalé Ollama y dejé disponible el modelo pequeño de Whisper. El servidor Python se inicia con systemd. Caddy recibe las solicitudes HTTPS y las pasa a la aplicación.

En la interfaz, la búsqueda de *Enter Sandman Metallica* devolvió diez canciones y mostró tres similares para la primera pista. También subí un WAV que mencionaba a Metallica después del segundo 100. Whisper reconoció las palabras y Qwen colocó *The Unforgiven* en el primer puesto. [Captura de la consulta escrita](informe/figuras/web-busqueda.png) · [Captura de la carga de audio](informe/figuras/web-audio.png)

Además hice cinco mediciones por consulta y método, con tres consultas iguales para TF-IDF y Qwen. Las 30 solicitudes medidas cumplieron la regla de los diez resultados y tres similares por canción. [Resultados de TF-IDF](informe/pruebas/tfidf.json) · [Resultados de Qwen](informe/pruebas/qwen.json)

## Cómo abrir el proyecto en tu equipo

Usa Python 3.12 y ejecuta estos comandos desde la raíz del repositorio.

```sh
cd UPSpotify/ampliado
python -m pip install -r requirements.txt
python servidor.py
```

Prueba `Gasolina Daddy Yankee`, `solo rock` o `mujer amam`. La reproducción de Apple Music en una dirección local HTTP puede quedar en modo adelanto. [Abrir UPSpotify en el navegador](http://127.0.0.1:8765)

### Activar Qwen y la búsqueda por audio

Con Ollama iniciado, ejecuta estos comandos desde la carpeta de la aplicación. Vuelve a generar el índice si cambias el catálogo o la versión del modelo. [Instalación de Ollama](https://ollama.com/)

```sh
ollama pull qwen3-embedding:0.6b
python busqueda_embeddings.py --lote 96
```

Para buscar por audio, instala el reconocimiento de voz y prepara el modelo.

```sh
python -m pip install -r requirements-voz.txt
python busqueda_voz.py --preparar
```

**Buscar por audio** acepta MP3 o WAV de hasta 15 minutos y 64 MB. El servidor acelera el archivo a 2× conservando el tono, transcribe con Whisper y elige un pasaje para el método de búsqueda seleccionado.

En el panel **Clasificar audio**, el botón **Identificar género** estima la etiqueta más probable entre 20 clases. Los porcentajes de esa sección son probabilidades del clasificador. [Evaluación sobre 231 pistas](UPSpotify/ampliado/evaluacion_avanzada.json)

### Probar la extracción de letras

Desde la carpeta de la aplicación, instala la dependencia y ejecuta la extracción con una salida distinta del archivo fuente.

```sh
python -m pip install -r requirements-scraping.txt
python extraer_letras.py --catalogo ../catalogo_inicial_sin_letras.csv --procesos 4 --salida ../catalogo_con_letras_extraidas.csv
```

La cantidad de textos que se pueden incorporar depende de las fuentes disponibles y de sus permisos de reutilización. [Formatos y opciones de los programas](UPSpotify/ampliado/LEEME.txt)

## Opción de despliegue en Render

El repositorio incluye un Blueprint para publicar una versión de prueba con Python 3.12.10. Esta versión usa las mismas 20.079 fichas, con las 17 letras completas y los 34 fragmentos documentados. Admite TF-IDF, sugerencias, recomendaciones, reproducción, descarga del CSV y clasificación de género. Para activar Qwen y Whisper, prepara Ollama, el índice del catálogo y el modelo de voz como se indica arriba. [Configuración de Render](render.yaml)

1. Guarda los cambios en GitHub.
2. En Render, abre **New → Blueprint** y conecta el repositorio de UPSpotify.
3. Elige la rama `main`, revisa el plan gratuito y pulsa **Deploy Blueprint**. Abre la dirección HTTPS que aparece en el panel cuando el servicio esté listo. [Guía de Render](https://render.com/docs/infrastructure-as-code#setup)

Render asigna el puerto y usa `/healthz` para comprobar el servicio. El plan gratuito suspende la aplicación tras 15 minutos sin tráfico. Los cambios guardados en su disco local se pierden cuando el servicio se suspende, reinicia o vuelve a desplegarse. Para actualizar el catálogo de esa versión, cambia el CSV en GitHub. [Límites del plan gratuito](https://render.com/docs/free)
