# UPSpotify

El [informe del Proyecto 1](informe/UPSpotify-LNCS.pdf) explica el catálogo, los dos buscadores y las pruebas con audio. La [guía de la entrega](informe/LEEME.md) reúne las fuentes LaTeX, las capturas y los pasos para repetir las pruebas.

Hicimos UPSpotify para encontrar canciones por título, artista, álbum, género o por una frase de la letra. El buscador muestra hasta diez resultados y permite escuchar cada pista desde la página. También se puede subir un audio para buscar por lo que se oye en la letra o para estimar el género del fragmento.

## Cómo abrir el proyecto

Usamos Python 3.12. La aplicación arranca con el servidor HTTP de la biblioteca estándar de Python y sirve una página hecha con HTML, CSS y JavaScript. El catálogo se lee desde un CSV.

```sh
cd UPSpotify/ampliado
python -m pip install -r requirements.txt
python servidor.py
```

Abre [UPSpotify en el navegador](http://127.0.0.1:8765). Prueba `Gasolina Daddy Yankee`, `solo rock` o `mujer amam`. El botón **Descargar CSV** entrega el catálogo que esté usando el servidor. El reproductor integrado usa Apple Music para las pistas del catálogo principal. En una dirección HTTP local, la reproducción puede quedar en modo adelanto.

## Cómo publicar en Render

UPSpotify usa `ThreadingHTTPServer`, de la biblioteca estándar de Python. El servidor carga el CSV, el modelo de género y los archivos HTML, CSS e imágenes de `UPSpotify/ampliado/web`. La web funciona sin base de datos. El SQLite que aparece en `transcribir_letras.py` guarda el progreso de esa herramienta local.

1. Desde la raíz del proyecto, guarda los cambios que quieres publicar con `git add` y `git commit`. Luego ejecuta `git push origin main` para subirlos al [repositorio de UPSpotify](https://github.com/Karla-Mendez-Valenzuela/UPSpotify).
2. En Render, abre **New → Blueprint** y conecta el repositorio de GitHub. Si GitHub pide acceso para la aplicación de Render, selecciona solo **UPSpotify**.
3. Elige la rama `main` y el archivo `render.yaml`. Revisa que el servicio esté en el plan **Free** y pulsa **Deploy Blueprint**. Cuando el servicio esté activo, abre la URL HTTPS que aparece en su panel. [Guía de Blueprints de Render](https://render.com/docs/infrastructure-as-code#setup)

El [Blueprint](render.yaml) instala las dependencias con `python -m pip install -r requirements.txt`. Arranca con este comando desde la raíz del repositorio.

```sh
python -u UPSpotify/ampliado/servidor.py --host 0.0.0.0 --catalogo UPSpotify/catalogo_con_letras_scraping.csv
```

Render fija el puerto mediante `PORT` y gestiona HTTPS. `/healthz` verifica que el servidor esté listo. El Blueprint fija Python en `3.12.10` y limita los hilos de cálculo con `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` y `MKL_NUM_THREADS`. El arranque web funciona sin contraseñas, claves privadas ni credenciales de base de datos. [Puertos y HTTPS en Render](https://render.com/docs/web-services)

La versión de Render usa las mismas 20.079 fichas, con 17 letras completas y 34 fragmentos documentados. Incluye búsqueda TF-IDF, sugerencias, canciones similares, descarga de ese CSV, Apple Music y predicción de género por audio. Qwen necesita Ollama y el índice del CSV correspondiente. La transcripción necesita Whisper. Ambas opciones se pueden ejecutar en local con los comandos de este README.

En el plan Free el servicio puede entrar en reposo tras 15 minutos sin tráfico. La primera visita puede tardar mientras vuelve a arrancar. Los cambios guardados directamente en el disco de Render se pierden al reiniciar, suspender o volver a desplegar el servicio. Para cambiar el catálogo, actualiza el CSV en GitHub. [Límites de Render Free](https://render.com/docs/free)

## Los dos catálogos de la entrega

| Archivo | Contenido |
| --- | --- |
| [Catálogo inicial sin letras](UPSpotify/catalogo_inicial_sin_letras.csv) | 20.079 pistas con título, artista, género, portada y enlace de reproducción. Es la copia que guardamos antes de incorporar las letras. |
| [Catálogo con las letras disponibles](UPSpotify/catalogo_artistas_conocidos.csv) | Las mismas 20.079 pistas, de 387 artistas, en el mismo orden. Es el archivo que usa la página al iniciar. |

En el catálogo activo, 12.260 pistas tienen texto en la columna `letra`. Hay 17 letras completas con procedencia registrada, 34 fragmentos registrados y 12.209 textos importados del CSV del proyecto.

El botón **Letra** abre el texto de la pista dentro de la página. El buscador también usa esa columna para encontrar una canción a partir de palabras o frases. Las letras se guardan como un solo campo CSV por pista, con comillas cuando contienen saltos de línea.

## Cómo calculamos la similitud

Representamos cada canción y la consulta con vectores. La similitud coseno mide cuánto se parecen sus direcciones. Se calcula dividiendo el producto punto entre el producto de las longitudes de los dos vectores.

```text
coseno(q, c) = (q · c) / (||q|| × ||c||)
```

En el listado, el porcentaje compara la consulta con cada canción. En **Canciones más similares**, el porcentaje compara la canción seleccionada con cada sugerencia. Si buscas `mujer amam`, el porcentaje del resultado indica cuánto se parece ese texto a la ficha. El porcentaje de una sugerencia indica cuánto se parece esa otra ficha a la canción que elegiste.

### TF-IDF

Primero asignamos un peso a cada palabra y a algunos pares de palabras. Una palabra recibe más peso si aparece en la ficha y es poco común en el catálogo. Para consultas con errores de escritura también usamos grupos de caracteres. Eso permite sugerir **Mujer Amante** al escribir `mujer amam`.

Si buscamos una frase de la letra, un índice aparte compara la consulta con la columna `letra`. Cuando encuentra la frase completa, añade al cálculo un rasgo de coincidencia literal con peso 2. Para las recomendaciones de este modo se comparan los metadatos de las canciones.

### Embeddings con Qwen

En el segundo modo, Qwen3-Embedding convierte la consulta y el texto de cada ficha en vectores de 512 dimensiones. El texto de cada canción incluye sus metadatos y la letra que esté disponible. Esto permite recuperar fichas con términos relacionados aunque no compartan todas las palabras de la consulta. También se da prioridad a una frase literal encontrada en la letra.

Guardamos los vectores de las 20.079 canciones en un índice para evitar procesar el catálogo en cada búsqueda. Con [Ollama](https://ollama.com/) iniciado, carga el modelo y vuelve a construir el índice si cambias el CSV o usas otra versión del modelo. Ejecuta los comandos desde `UPSpotify/ampliado`.

```sh
ollama pull qwen3-embedding:0.6b
python busqueda_embeddings.py --lote 96
```

### Resultados y canciones relacionadas

Los dos métodos devuelven hasta diez resultados. La primera canción muestra hasta tres canciones similares junto a su ficha. Para ver las similares de otra fila, pulsa **Escuchar** y revisa el bloque debajo del reproductor. El cálculo toma como referencia la canción elegida y excluye las canciones que ya salieron en el listado de búsqueda.

La [metodología del proyecto](UPSpotify/ampliado/METODOLOGIA_UPSpotify.md) incluye el flujo y el pseudocódigo de los dos métodos. Con la aplicación en ejecución, se pueden comprobar ambas rutas con estos comandos.

```sh
python verificar_busqueda.py --metodo coseno
python verificar_busqueda.py --metodo llm
```

## Scripts para las letras

[extraer_letras.py](UPSpotify/ampliado/extraer_letras.py) cruza las fichas por título y artista con el índice de fuentes. Consulta las páginas identificadas y guarda otra copia del catálogo. La cantidad de letras que puede añadir depende de las fuentes configuradas y los permisos de reutilización.

```sh
python -m pip install -r requirements-scraping.txt
python extraer_letras.py --catalogo ../catalogo_inicial_sin_letras.csv --procesos 4 --salida ../catalogo_con_letras_extraidas.csv
```

También incluimos [rellenar_letras_ovh.py](UPSpotify/ampliado/rellenar_letras_ovh.py), que consulta por título y artista y rellena celdas vacías en una copia del CSV. Usa fuentes que permitan el uso previsto de sus letras. Para cargar un lote con permisos documentados, [importar_letras.py](UPSpotify/ampliado/importar_letras.py) lee las columnas `id_apple`, `letra`, `fuente_letra` y `licencia_letra`. La [guía de la aplicación](UPSpotify/ampliado/LEEME.txt) explica los formatos y las opciones de cada script.

## Pruebas con audio

**Buscar por audio** acepta canciones completas en MP3 o WAV de hasta 15 minutos y 64 MB. El servidor acelera el audio a 2× conservando el tono, transcribe con Whisper y elige un pasaje para el método de búsqueda seleccionado. Se prepara con `python -m pip install -r requirements-voz.txt` y `python busqueda_voz.py --preparar`, desde la misma carpeta.

**Estimar género** analiza los rasgos del sonido y devuelve el género más probable entre 20 clases. Los porcentajes de esa sección son probabilidades del clasificador. La [evaluación del modelo](UPSpotify/ampliado/evaluacion_avanzada.json) registra los resultados sobre 231 pistas de prueba.
