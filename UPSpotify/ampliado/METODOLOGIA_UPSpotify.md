# Flujo de búsqueda y recomendación de UPSpotify

```mermaid
flowchart LR
    texto[Consulta escrita] --> consulta[Texto de consulta]
    audio[Archivo MP3 o WAV] --> whisper[Whisper local a 2x]
    whisper --> consulta
    catalogo[CSV con metadatos y textos disponibles] --> tf[Índice TF-IDF]
    catalogo --> qwen[Índice Qwen3-Embedding]
    consulta --> metodo{Método elegido}
    metodo --> tf
    metodo --> qwen
    tf --> ranking[Hasta 10 resultados por coseno]
    qwen --> ranking
    ranking --> relacionados[Cada resultado con sus 3 canciones más similares por coseno]
    ranking -. IDs excluidos .-> relacionados
    relacionados --> reproducir[Escoger una canción para escucharla]
```

## Pseudocódigo

```text
si la entrada es un archivo de audio
    acelerar el audio completo a 2x conservando el tono
    transcribir el archivo con Whisper local
    escoger un pasaje de la transcripción como consulta

cargar los vectores de las canciones para el método seleccionado
representar la consulta con TF-IDF o Qwen3-Embedding
si se busca una frase literal con TF-IDF
    incorporar el rasgo de coincidencia de la frase a los vectores de letras
ordenar las canciones por similitud coseno y tomar hasta 10

para cada canción devuelta
    calcular similitud coseno entre su vector y el resto del catálogo
    excluir la canción seleccionada y todos los resultados de la consulta
    tomar hasta 3 candidatos por orden de similitud
```

El modo TF-IDF usa palabras y pares de palabras. Las consultas con errores pueden usar fragmentos de caracteres. Para buscar a partir de un fragmento se indexa la columna `letra`. Si alguna letra contiene la frase, se agrega al cálculo del coseno un rasgo de peso 2 para la coincidencia literal y se conservan los demás resultados con similitud positiva. Las recomendaciones en este modo comparan vectores de metadatos. Qwen usa vectores normalizados de 512 dimensiones que incluyen metadatos y letras disponibles, da prioridad a coincidencias literales y aplica el mismo criterio de exclusión para las recomendaciones.

El CSV tiene 20.079 fichas. Hay 12.260 con texto de letra, incluidas 17 letras completas con procedencia registrada, 34 fragmentos y 12.209 textos importados del CSV del proyecto. El archivo recibido no registra la fuente ni la licencia de esos textos importados. La aplicación identifica su procedencia como texto del CSV del proyecto y etiqueta los fragmentos registrados.

La interfaz muestra automáticamente las tres recomendaciones junto al primer resultado. Al pulsar «Escuchar» en cualquier otra fila, sus recomendaciones se muestran debajo del reproductor.
