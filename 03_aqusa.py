"""Paso 3: ejecuta AQUSA sobre las historias muestreadas y convierte sus alertas.

Uso:  python 03_aqusa.py            (150 historias de evaluacion)
      python 03_aqusa.py --piloto   (30 historias de calibracion)
Requiere aqusa-core clonado en aqusa/aqusa-core (ver README). La primera vez
aplica un parche de compatibilidad para Python >= 3.13 (no cambia las reglas).
Salida: resultados/aqusa.csv (0/1 por criterio) y resultados/aqusa_alertas.csv
"""
import argparse
import re
import shutil
import subprocess
import sys

import nltk
import pandas as pd

import config as C

DIR_CORE = C.DIR_AQUSA / "aqusa-core"
VIEJO = "    for kwarg in kwargs:\n      exec(kwarg+'='+ str(kwargs[kwarg]))\n    for defect_type in ERROR_KINDS[kind]:\n      if eval(defect_type['rule']):\n        add_defect(str(story.id), kind, defect_type['subkind'], eval(defect_type['highlight']), story.title)"
NUEVO = ("    # Parche de compatibilidad (Python >= 3.13, PEP 667): exec() ya no crea variables\n"
         "    # locales visibles para eval(); se pasa un espacio de nombres explicito.\n"
         "    ns = {'kind': kind, 'story': story, 'allStories': allStories}\n"
         "    for kwarg in kwargs:\n      ns[kwarg] = eval(str(kwargs[kwarg]))\n"
         "    for defect_type in ERROR_KINDS[kind]:\n      if eval(defect_type['rule'], globals(), ns):\n"
         "        add_defect(str(story.id), kind, defect_type['subkind'], eval(defect_type['highlight'], globals(), ns), story.title)")
PATRON = re.compile(r'Story #(\d+): "(.*?)"\n\s+Defect type: ([a-z_]+)\.([a-z_]+)\n\s+Message: (.*?)\n', re.S)


def parchear():
    ruta = DIR_CORE / "corefiles" / "analyzer.py"
    datos = ruta.read_bytes()
    crlf = b"\r\n" in datos
    texto = datos.decode("utf-8").replace("\r\n", "\n")
    if "ns = {'kind': kind" in texto:
        return
    if VIEJO not in texto:
        sys.exit("No reconozco la version de analyzer.py; revisa el parche manualmente.")
    texto = texto.replace(VIEJO, NUEVO)
    if crlf:
        texto = texto.replace("\n", "\r\n")
    ruta.write_bytes(texto.encode("utf-8"))
    print("Parche de compatibilidad aplicado a aqusa-core/corefiles/analyzer.py")


def asegurar_nltk():
    for recurso, paquete in [("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab"),
                             ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
                             ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
                             ("corpora/wordnet", "wordnet")]:
        try:
            nltk.data.find(recurso)
        except LookupError:
            nltk.download(paquete, quiet=True)


def main():
    if not (DIR_CORE / "aqusacore.py").exists():
        sys.exit("Clona aqusa-core en aqusa/aqusa-core:\n  git clone https://github.com/RELabUU/aqusa-core aqusa/aqusa-core")
    ap = argparse.ArgumentParser()
    ap.add_argument("--piloto", action="store_true")
    piloto = ap.parse_args().piloto
    archivo = "calibracion.csv" if piloto else "historias.csv"
    prefijo = "piloto_" if piloto else ""
    historias = pd.read_csv(C.DIR_DATOS / archivo, dtype={"id": str})
    parchear()
    asegurar_nltk()

    alertas = []
    for proy, grupo in historias.groupby("proyecto"):
        grupo = grupo.reset_index(drop=True)
        origen = C.DIR_AQUSA / "entrada" / f"{proy}.txt"
        shutil.copy(origen, DIR_CORE / "input" / f"qus_{proy}.txt")
        salida = DIR_CORE / "output" / f"qus_{proy}.txt"
        if salida.exists():
            salida.unlink()
        r = subprocess.run([sys.executable, "aqusacore.py", "-i", f"qus_{proy}.txt", "-o", f"qus_{proy}", "-f", "txt"],
                           cwd=DIR_CORE, capture_output=True, text=True)
        if r.returncode != 0 or not salida.exists():
            sys.exit(f"AQUSA fallo en {proy}:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")
        texto = salida.read_text(encoding="utf-8", errors="replace") + "\n"
        n = 0
        for num, titulo, kind, subkind, msg in PATRON.findall(texto):
            fila = grupo.iloc[int(num) - 1]
            if fila["historia"].strip() != titulo.strip():
                sys.exit(f"Desalineacion en {proy}, historia #{num}. Revisa el archivo de entrada.")
            alertas.append({"id": fila["id"], "proyecto": proy, "criterio": C.AQUSA_A_CRITERIO.get(kind, "fuera_de_alcance"),
                            "tipo": kind, "subtipo": subkind, "mensaje": msg.strip(), "historia": fila["historia"]})
            n += 1
        print(f"{proy}: {n} alertas")

    al = pd.DataFrame(alertas, columns=["id", "proyecto", "criterio", "tipo", "subtipo", "mensaje", "historia"])
    C.DIR_RESULTADOS.mkdir(exist_ok=True)
    al.to_csv(C.DIR_RESULTADOS / f"{prefijo}aqusa_alertas.csv", index=False)
    res = historias[["id"]].copy()
    for c in C.COMPARTIDOS:
        ids = set(al.loc[al["criterio"] == c, "id"])
        res[c] = res["id"].isin(ids).astype(int)
    res.to_csv(C.DIR_RESULTADOS / f"{prefijo}aqusa.csv", index=False)
    print("\nDefectos detectados por criterio:")
    print(res[C.COMPARTIDOS].sum().to_string())
    print(f"Alertas fuera de alcance (unique): {(al['criterio'] == 'fuera_de_alcance').sum()}")


if __name__ == "__main__":
    main()
