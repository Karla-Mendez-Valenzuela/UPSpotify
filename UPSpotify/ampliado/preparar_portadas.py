"""Construye portadas.json con enlaces del proveedor o un diseño generado."""

import argparse
import csv
import html
import io
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen


DIRECTORIO = Path(__file__).resolve().parent
METADATOS_MTG = "https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw.meta.tsv"
IMAGEN_JAMENDO = "https://usercontent.jamendo.com?"
FMA = {"freemusicarchive.org", "www.freemusicarchive.org"}
IMAGENES = {"image/jpeg", "image/png", "image/webp", "image/avif"}
GENERADA = {"url": "", "tipo": "generada"}


def originales(url):
    return {"url": url, "tipo": "original"}


def solicitud(url, metodo="GET"):
    return Request(url, headers={"User-Agent": "UPSpotify/1.0 (catalogo academico)"}, method=metodo)


def pagina(url, dominios):
    try:
        with urlopen(solicitud(url), timeout=5) as respuesta:
            destino = urlparse(respuesta.geturl())
            if destino.scheme != "https" or destino.hostname not in dominios:
                return ""
            if respuesta.headers.get_content_type() != "text/html":
                return ""
            return respuesta.read(4_000_000).decode("utf-8", errors="replace")
    except (OSError, URLError, ValueError):
        return ""


def comprobar_imagen(url):
    try:
        with urlopen(solicitud(url, "HEAD"), timeout=5) as respuesta:
            if respuesta.headers.get_content_type() in IMAGENES:
                return "original"
            return "generica"
    except (OSError, URLError, ValueError):
        return "sin_respuesta"


def albumes_mtg(archivo):
    if archivo:
        handle = archivo.open(encoding="utf-8-sig", newline="")
    else:
        handle = io.TextIOWrapper(urlopen(solicitud(METADATOS_MTG), timeout=20), encoding="utf-8-sig")
    with handle:
        albumes = {}
        for fila in csv.DictReader(handle, delimiter="\t"):
            pista = fila["TRACK_ID"].removeprefix("track_").lstrip("0")
            album = fila["ALBUM_ID"].removeprefix("album_").lstrip("0")
            if pista.isdigit() and album.isdigit():
                albumes[pista] = album
        return albumes


def imagen_album(album, pista):
    return IMAGEN_JAMENDO + urlencode({"type": "album", "id": album, "width": 300, "trackid": pista})


def portada_widget(pista):
    cuerpo = pagina("https://widgets.jamendo.com/v3/track/" + pista, {"widgets.jamendo.com"})
    patron = r'"id"\s*:\s*"' + re.escape(pista) + r'"[^{}]{0,1800}?"image"\s*:\s*"([^"]+)"'
    coincidencia = re.search(patron, cuerpo.replace(r"\/", "/"))
    if coincidencia is None:
        return GENERADA
    imagen = html.unescape(coincidencia[1])
    url = urlparse(imagen)
    if url.scheme == "https" and url.hostname == "usercontent.jamendo.com" and comprobar_imagen(imagen) == "original":
        return originales(imagen)
    return GENERADA


class PortadaFMA(HTMLParser):
    def __init__(self, pista):
        super().__init__(convert_charrefs=True)
        self.pista = pista
        self.coincide = False
        self.candidatas = []

    def handle_starttag(self, tag, attrs):
        datos = dict(attrs)
        if "data-track-info" in datos:
            try:
                pista = json.loads(datos["data-track-info"])
            except (TypeError, ValueError):
                pista = {}
            self.coincide |= str(pista.get("id")) == self.pista
        if tag != "img" or not datos.get("src"):
            return
        try:
            url = urlparse(datos["src"])
        except ValueError:
            return
        if url.scheme != "https" or url.hostname not in FMA or url.path.rstrip("/") != "/image":
            return
        parametros = parse_qs(url.query)
        archivo = parametros.get("file", [""])[0]
        tipo = parametros.get("type", [""])[0]
        raices = {
            "album": ("images/albums/", "image/"),
            "track": ("images/tracks/", "track_image/"),
        }.get(tipo, ())
        raiz = next((prefijo for prefijo in raices if archivo.startswith(prefijo)), None)
        if raiz is None:
            return
        nombre = archivo.removeprefix(raiz).strip(" /").casefold()
        if not nombre or re.search(r"default|placeholder|no[-_ ]?image|generic|blank[-_ ]?cover", nombre):
            return
        clases = (datos.get("class") or "").split()
        if not {"object-cover", "h-full", "w-full"}.issubset(clases):
            return
        self.candidatas.append(datos["src"])


def portada_fma(trabajo, plazo):
    pista, enlace = trabajo
    if time.monotonic() >= plazo:
        return pista, GENERADA
    url = urlparse(enlace)
    if url.scheme != "https" or url.hostname not in FMA or not url.path.startswith("/music/"):
        return pista, GENERADA
    parser = PortadaFMA(pista.removeprefix("fma_"))
    parser.feed(pagina(enlace, FMA))
    # Las dos primeras imágenes del encabezado son la miniatura y su fondo de la misma pista.
    if parser.coincide and parser.candidatas:
        return pista, originales(parser.candidatas[min(1, len(parser.candidatas) - 1)])
    return pista, GENERADA


def guardar(ruta, portadas):
    temporal = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=ruta.parent, delete=False) as archivo:
            temporal = Path(archivo.name)
            json.dump(portadas, archivo, ensure_ascii=False, separators=(",", ":"))
            archivo.write("\n")
        os.replace(temporal, ruta)
    finally:
        if temporal is not None:
            temporal.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalogo", type=Path, default=DIRECTORIO / "upspotify_con_letras.csv")
    cli.add_argument("--metadatos-jamendo", type=Path, help="TSV original de MTG-Jamendo. Si se omite, se lee la fuente pública.")
    cli.add_argument("--salida", type=Path, default=DIRECTORIO / "portadas.json")
    cli.add_argument("--limite-fma", type=int, default=800)
    cli.add_argument("--segundos-fma", type=int, default=80)
    cli.add_argument("--reutilizar-fma", action="store_true", help="conserva enlaces FMA ya hallados en la salida")
    opciones = cli.parse_args()
    if opciones.salida.resolve() == opciones.catalogo.resolve():
        cli.error("la salida debe estar en una ruta distinta del catálogo")
    if opciones.limite_fma < 0 or opciones.segundos_fma < 1:
        cli.error("el límite debe ser no negativo y los segundos positivos")
    csv.field_size_limit(2**22)
    with opciones.catalogo.open(encoding="utf-8-sig", newline="") as archivo:
        pistas = list(csv.DictReader(archivo))
    portadas = {fila["id"]: GENERADA for fila in pistas}
    if len(portadas) != len(pistas):
        cli.error("el catálogo contiene identificadores duplicados")
    anteriores = json.loads(opciones.salida.read_text(encoding="utf-8")) if (
        opciones.reutilizar_fma and opciones.salida.is_file()
    ) else {}
    albumes = albumes_mtg(opciones.metadatos_jamendo)
    fma, sin_album, muestra = [], [], {}
    for fila in pistas:
        pista = fila["id"]
        if pista.startswith("fma_"):
            anterior = anteriores.get(pista, {})
            enlace = urlparse(anterior.get("url", ""))
            if (anterior.get("tipo") == "original" and enlace.scheme == "https"
                    and enlace.hostname in FMA and enlace.path.rstrip("/") == "/image"):
                portadas[pista] = anterior
            else:
                fma.append((pista, fila["url_cancion"]))
        elif pista in albumes:
            portada = imagen_album(albumes[pista], pista)
            portadas[pista] = originales(portada)
            muestra.setdefault(fila["genero"], []).append((pista, portada))
        elif pista.isdigit():
            sin_album.append(pista)

    sample = [grupo[i] for grupo in muestra.values() for i in (0, len(grupo) // 2, len(grupo)-1)]
    muestras_activos = Counter()
    with ThreadPoolExecutor(max_workers=10) as pool:
        for (pista, _), estado in zip(sample, pool.map(comprobar_imagen, (url for _, url in sample))):
            muestras_activos[estado] += 1
            if estado == "generica":
                portadas[pista] = GENERADA
        for pista, resultado in zip(sin_album, pool.map(portada_widget, sin_album)):
            portadas[pista] = resultado
        print("Jamendo. Muestra de imágenes por género:", dict(muestras_activos), flush=True)
        if muestra and not muestras_activos["original"]:
            print("No se comprobaron portadas de álbum activas en Jamendo. Se usarán diseños generados.", file=sys.stderr)
            for grupo in muestra.values():
                for pista, _ in grupo:
                    portadas[pista] = GENERADA
        plazo = time.monotonic() + opciones.segundos_fma
        for pista, resultado in pool.map(lambda trabajo: portada_fma(trabajo, plazo), fma[:opciones.limite_fma]):
            portadas[pista] = resultado
    guardar(opciones.salida, portadas)
    resumen = Counter(("FMA" if id.startswith("fma_") else "Jamendo", resultado["tipo"])
                     for id, resultado in portadas.items())
    print("Portadas por proveedor y tipo:", dict(resumen), flush=True)


if __name__ == "__main__":
    main()
