# Cómo funciona la búsqueda de UPSpotify

Trabajé con un catálogo de **20.079 canciones**. De ese total, 12.260 tienen texto disponible. Incorporé 12.209 textos del CSV de trabajo, 17 letras completas con procedencia registrada y 34 fragmentos registrados. Cada método representa el catálogo y la consulta con vectores para calcular qué canciones aparecen primero.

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

Con **TF-IDF** calculo el peso de las palabras y de sus pares. Para una frase de la letra uso un índice propio. Si encuentro el pasaje exacto, incorporo un rasgo con peso 2 y conservo los demás resultados con similitud positiva. Para sugerir canciones cuando hay un error de escritura también comparo grupos de caracteres.

Con **Qwen** represento los metadatos y la letra disponible con vectores normalizados de 512 dimensiones. Genero antes los vectores de las canciones y calculo el de la consulta al momento de buscar. En este modo también doy prioridad a las coincidencias literales de la letra.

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

En TF-IDF uso los metadatos para calcular las recomendaciones. En Qwen uso los vectores del catálogo con las letras disponibles. Las tres similares de la primera canción aparecen junto al resultado. Al pulsar **Escuchar** en otra fila, aparecen debajo del reproductor las que corresponden a esa pista. [Captura de una búsqueda](../../informe/figuras/web-busqueda.png) · [Captura de la carga de audio](../../informe/figuras/web-audio.png)
