"""Funciones compartidas por los scripts."""
import json
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd

import config as C


def cargar_env():
    """Carga variables de un archivo .env sencillo (CLAVE=valor)."""
    ruta = C.RAIZ / ".env"
    if ruta.exists():
        for linea in ruta.read_text(encoding="utf-8").splitlines():
            linea = linea.strip()
            if linea and not linea.startswith("#") and "=" in linea:
                k, v = linea.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def leer_historias_txt(ruta: Path) -> list[str]:
    """Lee un archivo de la coleccion de Dalpiaz: una historia por linea."""
    texto = ruta.read_bytes().decode("utf-8", errors="replace")
    historias = []
    for linea in texto.splitlines():
        linea = linea.strip().strip('"').strip()
        if len(linea) >= 15:
            historias.append(re.sub(r"\s+", " ", linea))
    return historias


# Deteccion simple de la plantilla de cada historia ------------------------
_ROL = re.compile(r"^\s*(as an|as a|as the|as)\b", re.I)
_MEDIO = re.compile(r"\b(i want to|i want|i would like to|i'd like to|i would like|"
                    r"i need to|i need|i can|i am able to|i'm able to|i should be able to)\b", re.I)
_FIN = re.compile(r"\b(so that|in order to|so)\b", re.I)


def plantilla_de(historia: str) -> str:
    rol = _ROL.search(historia)
    medio = _MEDIO.search(historia)
    fin = _FIN.search(historia[medio.end():]) if medio else None
    partes = [(rol.group(1).capitalize() if rol else "?") + " <role>",
              (re.sub(r"^i\b", "I", medio.group(1).lower()) if medio else "?") + " <goal>"]
    if fin:
        partes.append(fin.group(1).lower() + " <benefit>")
    return ", ".join(partes)


def plantilla_predominante(historias: list[str]) -> str:
    conteo = Counter(plantilla_de(h) for h in historias)
    return conteo.most_common(1)[0][0]


# Anotaciones ---------------------------------------------------------------
def leer_anotacion(ruta: Path, hoja: str) -> pd.DataFrame:
    df = pd.read_excel(ruta, sheet_name=hoja, dtype={"id": str})
    faltan = [c for c in ["id"] + C.CLAVES if c not in df.columns]
    if faltan:
        raise SystemExit(f"{ruta.name}/{hoja}: faltan columnas {faltan}")
    return df


def validar_binario(df: pd.DataFrame, nombre: str):
    for c in C.CLAVES:
        malos = df[~df[c].isin([0, 1])]
        if len(malos):
            ids = ", ".join(malos["id"].astype(str).head(10))
            raise SystemExit(f"{nombre}: la columna '{c}' tiene celdas vacias o distintas de 0/1 "
                             f"(ids: {ids}). Completa la anotacion antes de continuar.")


def leer_jsonl(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    filas = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            filas.append(json.loads(linea))
    return filas
