# Cómo funciona la búsqueda de UPSpotify

El catálogo reúne **20.079 canciones**. De ese total, 12.260 tienen texto disponible. Se incorporaron 12.209 textos del CSV de trabajo, 17 letras completas y 34 fragmentos. Cada método representa el catálogo y la consulta con vectores para ordenar los resultados.

## De la consulta a los resultados

```mermaid
flowchart LR
    texto[Consulta escrita] --> consulta[Texto de consulta]
    audio[Archivo MP3 o WAV] --> tempo[Audio a doble velocidad]
    tempo --> whisper[Transcripción con Whisper]
    whisper --> consulta
    catalogo[Catálogo con metadatos y letras disponibles] --> tf[Índice TF-IDF]
    catalogo --> qwen[Índice de Qwen]
    consulta --> metodo{Método elegido}
    metodo --> tf
    metodo --> qwen
    tf --> ranking[Hasta diez resultados ordenados por coseno]
    qwen --> ranking
    ranking --> similares[Hasta tres canciones similares por resultado]
    similares --> reproducir[Escuchar la canción elegida]
```

### TF-IDF y Qwen

**TF-IDF** calcula el peso de las palabras y de sus pares. La búsqueda por frase consulta un índice de letras. Cuando se encuentra el pasaje exacto, el buscador incorpora un rasgo con peso 2 y conserva los demás resultados con similitud positiva. La comparación de grupos de caracteres permite sugerir canciones aunque la consulta tenga un error de escritura.

**Qwen** representa los metadatos y la letra disponible con vectores normalizados de 512 dimensiones. Los vectores del catálogo se generan de antemano. El vector de la consulta se calcula al momento de buscar. Este modo también da prioridad a las coincidencias literales de la letra.

### Pseudocódigo

```text
Si se recibe audio
    Acelerar a 2× conservando el tono
    Transcribir con Whisper y escoger un pasaje para la consulta

Representar la consulta con TF-IDF o Qwen
Ordenar las canciones por similitud coseno con la consulta
Tomar hasta diez resultados

Para cada canción del listado
    Comparar su vector con los de las demás canciones
    Excluir todas las pistas devueltas en la búsqueda
    Tomar hasta tres canciones similares
```

TF-IDF usa los metadatos para calcular las canciones similares. Qwen usa los vectores del catálogo con las letras disponibles. Las tres similares de la primera canción aparecen junto al resultado. Al pulsar **Escuchar** en otra fila, sus similares aparecen debajo del reproductor. [Captura de una búsqueda](../../informe/figuras/web-busqueda.png) · [Captura de la carga de audio](../../informe/figuras/web-audio.png)
