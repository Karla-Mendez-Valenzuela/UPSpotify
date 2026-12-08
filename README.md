# UPSpotify

UPSpotify permite buscar entre **20.079 canciones de 387 artistas** por título, intérprete, álbum, género o una frase de la letra. También recibe un archivo de audio y busca con las palabras que reconoce Whisper. La página muestra las portadas, abre las letras disponibles y usa Apple Music para reproducir las pistas del catálogo.

## Informe y defensa

La presentación recorre la preparación del catálogo, la búsqueda, los experimentos y la publicación en Ubuntu. La última parada muestra la búsqueda «Vivo por amarte» y las recomendaciones de la segunda pista. [Presentación en Prezi](https://prezi.com/p/aoigc_wuvc_t/upspotify--de-la-frase-a-la-cancion/)

El informe recoge el método, los resultados y las limitaciones del proyecto en 12 páginas con el formato Springer LNCS. [Informe en PDF](informe/UPSpotify-LNCS.pdf) · [Fuente en LaTeX](informe/main.tex) · [Guía para repetir las pruebas](informe/LEEME.md)

## Preparación del catálogo

El equipo consultó la API de iTunes para Ecuador a partir de una lista de intérpretes. De cada ficha se tomó el identificador, el título, los créditos, el álbum, el género y el enlace de reproducción. El campo `artworkUrl100` proporcionó el enlace de la portada que se guardó en `url_portada`. Tras depurar los registros repetidos, las dos versiones del CSV conservaron las mismas canciones en el mismo orden. [Catálogo de metadatos](UPSpotify/catalogo_inicial_sin_letras.csv) · [Catálogo que usa la aplicación](UPSpotify/catalogo_artistas_conocidos.csv)

Las letras se buscaron por título e intérprete. El programa guarda la letra o el fragmento disponible. Los textos del CSV de trabajo se incorporaron por identificador de pista. También se probó la consulta a lyrics.ovh para completar celdas vacías. [Extracción de letras y fragmentos](UPSpotify/ampliado/extraer_letras.py) · [Consulta por título e intérprete](UPSpotify/ampliado/rellenar_letras_ovh.py) · [Importación por identificador](UPSpotify/ampliado/importar_letras.py)

El catálogo quedó con **12.260 pistas con texto**. Se incorporaron 12.209 textos del CSV de trabajo y se añadieron 17 letras completas y 34 fragmentos. Cada texto ocupa una celda del CSV y conserva sus saltos de línea. En la página, **Letra** abre el texto disponible y **Descargar CSV** entrega el catálogo que usa el servidor.

## Búsqueda y canciones similares

- **TF-IDF** da más peso a las palabras y a los pares de palabras que distinguen una ficha. Una coincidencia literal en el índice de letras añade un rasgo con peso 2 al cálculo. La comparación por grupos de caracteres permite sugerir *Mujer Amante* al escribir `mujer amam`.
- **Qwen** convierte el texto en un vector de 512 dimensiones, también llamado *embedding*. Esto permite acercar textos relacionados aunque usen palabras distintas. Los vectores de las fichas, con sus metadatos y la letra disponible, se calculan por adelantado. En cada búsqueda se genera el vector de la consulta.

Ambos métodos usan la similitud coseno para ordenar hasta diez resultados. Para cada pista se buscan hasta tres canciones similares fuera de ese listado. El porcentaje de un resultado compara la consulta con la canción. El porcentaje de una recomendación compara la pista elegida con otra del catálogo. Las similares de la primera pista aparecen junto al resultado. Al pulsar **Escuchar** en otra pista, sus similares aparecen debajo del reproductor. [Diagrama y pseudocódigo](UPSpotify/ampliado/METODOLOGIA_UPSpotify.md)

## Resultados de las pruebas

En la prueba local con TF-IDF, «Vivo por amarte» devolvió diez canciones distintas. Al pulsar **Escuchar** en la segunda, *Por Amarte* de Enrique Iglesias, aparecieron *Escape*, *Bailamos* y *Hero*. Las tres pistas estaban fuera del listado inicial. [Diez resultados](informe/figuras/vivo-por-amarte-resultados.png) · [Recomendaciones de la segunda pista](informe/figuras/vivo-por-amarte-segunda.png)

Las tres consultas se ejecutaron con ambos métodos. En cada caso se midieron cinco solicitudes después de una de calentamiento. La mediana es el tercer tiempo al ordenar esas cinco mediciones. Las 30 respuestas devolvieron diez resultados y tres canciones similares por resultado fuera de la lista principal. [Registros de TF-IDF](informe/pruebas/tfidf.json) · [Registros de Qwen](informe/pruebas/qwen.json)

| Consulta | Mediana TF-IDF | Mediana Qwen |
| --- | ---: | ---: |
| Gasolina Daddy Yankee | 40,6 ms | 897,6 ms |
| Enter Sandman Metallica | 45,9 ms | 892,2 ms |
| solo rock | 28,7 ms | 750,9 ms |

La latencia se midió por HTTPS en la red local. Para *Gasolina*, 897,6 ms equivalen a 0,8976 segundos. TF-IDF respondió más rápido en las tres consultas medidas. En el ensayo con la grabación completa de *La traviata*, TF-IDF recuperó dos versiones de la obra, en los puestos 2 y 3. Con Qwen, ninguna versión apareció entre las diez primeras. [Pruebas con canto](informe/pruebas/canto.json)

Los dos puntos extra del proyecto fueron la **búsqueda con Qwen** y la **búsqueda por audio con Whisper**. En la prueba con un WAV que contenía voz después del segundo 100, los dos buscadores situaron *The Unforgiven* en primer lugar. [Captura de la búsqueda escrita](informe/figuras/web-busqueda.png) · [Captura de la búsqueda por audio](informe/figuras/web-audio.png) · [Registro del ensayo con voz](informe/pruebas/audio.json)

La función **Clasificar audio** estima el género a partir de la señal musical. La variante ponderada de Discogs-EffNet acertó la primera opción en 68 de 231 pistas (29,44 %). La etiqueta de referencia apareció entre las tres primeras en el 54,98 % de las pistas. En la captura, el 29,04 % de Country corresponde a la estimación de una sola grabación. [Captura de la clasificación](informe/figuras/web-genero.png) · [Evaluación de los modelos](UPSpotify/ampliado/evaluacion_avanzada.json)

## Publicación en Ubuntu

La aplicación se instaló en una máquina virtual con Ubuntu 26.04 LTS, 4 vCPU, 8 GB de RAM y 100 GiB de disco. El dominio se configuró en IONOS y Sophos dirige las solicitudes HTTPS a Caddy. En Ubuntu, Caddy recibe el tráfico con un certificado de Let's Encrypt y lo pasa al servidor Python, administrado por systemd. [Demo de UPSpotify](https://upspotify.com/)

## Cómo abrir el proyecto en tu equipo

Los comandos se ejecutan desde la raíz del repositorio con Python 3.12.

```sh
cd UPSpotify/ampliado
python -m pip install -r requirements.txt
python servidor.py
```

El buscador se puede probar con `Gasolina Daddy Yankee`, `solo rock` o `mujer amam`. La reproducción de Apple Music en una dirección local HTTP puede quedar en modo adelanto. [Abrir UPSpotify en el navegador](http://127.0.0.1:8765)

### Activar Qwen y la búsqueda por audio

Con Ollama iniciado, los siguientes comandos descargan el modelo y generan el índice desde la carpeta de la aplicación. El índice se vuelve a generar si cambia el catálogo o la versión del modelo. [Instalación de Ollama](https://ollama.com/)

```sh
ollama pull qwen3-embedding:0.6b
python busqueda_embeddings.py --lote 96
```

Para habilitar la búsqueda por audio se instalan las dependencias de voz y se prepara el modelo.

```sh
python -m pip install -r requirements-voz.txt
python busqueda_voz.py --preparar
```

**Buscar por audio** acepta MP3 o WAV de hasta 15 minutos y 64 MB. El servidor acelera el archivo a 2× conservando el tono, transcribe con Whisper y elige un pasaje para el método de búsqueda seleccionado.

En el panel **Clasificar audio**, el botón **Identificar género** muestra las tres etiquetas con mayor probabilidad entre 20 clases.

### Probar la extracción de letras

La extracción se ejecuta desde la carpeta de la aplicación. El ejemplo guarda la salida en un archivo distinto al de entrada.

```sh
python -m pip install -r requirements-scraping.txt
python extraer_letras.py --catalogo ../catalogo_inicial_sin_letras.csv --procesos 4 --salida ../catalogo_con_letras_extraidas.csv
```

La cantidad de textos que se pueden incorporar depende de las fuentes disponibles y de sus permisos de reutilización. [Formatos y opciones de los programas](UPSpotify/ampliado/LEEME.txt)

## Opción de despliegue en Render

El repositorio incluye un Blueprint para publicar una versión de prueba con Python 3.12.10. Esta versión usa las mismas 20.079 fichas, con las 17 letras completas y los 34 fragmentos documentados. Admite TF-IDF, sugerencias, recomendaciones, reproducción, descarga del CSV y clasificación de género. Qwen y Whisper se preparan con los pasos de instalación anteriores. [Configuración de Render](render.yaml)

1. Se guardan los cambios en GitHub.
2. En Render, se abre **New → Blueprint** y se conecta el repositorio de UPSpotify.
3. Se elige la rama `main` y el plan gratuito. Al finalizar **Deploy Blueprint**, el panel muestra la dirección HTTPS del servicio. [Guía de Render](https://render.com/docs/infrastructure-as-code#setup)

Render asigna el puerto y usa `/healthz` para comprobar el servicio. El plan gratuito suspende la aplicación tras 15 minutos sin tráfico. Los cambios guardados en su disco local se pierden cuando el servicio se suspende, reinicia o vuelve a desplegarse. El catálogo de esa versión se actualiza mediante el CSV de GitHub. [Límites del plan gratuito](https://render.com/docs/free)
