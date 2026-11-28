"""Paso 2: acuerdo entre anotadores y construccion de la referencia.

Uso:
  python 02_acuerdo.py                 calcula kappa y genera anotacion/desacuerdos.xlsx
  python 02_acuerdo.py --hoja Calibracion   igual, sobre la ronda de calibracion
  python 02_acuerdo.py --congelar      aplica las decisiones de consenso y crea datos/referencia.csv
  python 02_acuerdo.py --hoja Calibracion --congelar   crea datos/calibracion_consenso.csv

El kappa se guarda la primera vez (antes del consenso) y no se sobrescribe salvo
con --recalcular, para que el valor reportado sea el del acuerdo independiente.
"""
import argparse
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

import config as C
from comun import leer_anotacion, validar_binario


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hoja", default="Evaluacion", choices=["Evaluacion", "Calibracion"])
    ap.add_argument("--congelar", action="store_true")
    ap.add_argument("--recalcular", action="store_true")
    args = ap.parse_args()

    a = leer_anotacion(C.DIR_ANOTACION / "anotador_A.xlsx", args.hoja)
    b = leer_anotacion(C.DIR_ANOTACION / "anotador_B.xlsx", args.hoja)
    validar_binario(a, f"anotador_A/{args.hoja}")
    validar_binario(b, f"anotador_B/{args.hoja}")
    comunes = a.merge(b[["id"] + C.CLAVES], on="id", suffixes=("_A", "_B"))
    ruta_desac = C.DIR_ANOTACION / f"desacuerdos_{args.hoja.lower()}.xlsx"

    if args.congelar:
        ref = a[["id", "proyecto", "historia"] + C.CLAVES].copy()
        if ruta_desac.exists():
            d = pd.read_excel(ruta_desac, dtype={"id": str})
            pend = d[~d["consenso"].isin([0, 1])]
            if len(pend):
                sys.exit(f"Hay {len(pend)} desacuerdos sin decision en la columna 'consenso' de {ruta_desac.name}.")
            for _, f in d.iterrows():
                ref.loc[ref["id"] == f["id"], f["criterio"]] = int(f["consenso"])
            print(f"Aplicadas {len(d)} decisiones de consenso.")
        destino = "referencia.csv" if args.hoja == "Evaluacion" else "calibracion_consenso.csv"
        if args.hoja == "Calibracion":
            ref = ref.merge(pd.read_csv(C.DIR_DATOS / "calibracion.csv", dtype={"id": str})[["id", "plantilla"]], on="id")
            ref = ref.rename(columns={"plantilla": "plantilla_proyecto"})
        ref.to_csv(C.DIR_DATOS / destino, index=False)
        prev = ref[C.CLAVES].mean().round(3)
        print(f"Creado: datos/{destino}\nPrevalencia de cada defecto:")
        print(prev.to_string())
        return

    filas, desac = [], []
    for c in C.CLAVES:
        ya, yb = comunes[f"{c}_A"].astype(int), comunes[f"{c}_B"].astype(int)
        kappa = cohen_kappa_score(ya, yb) if (ya.nunique() > 1 or yb.nunique() > 1) else float("nan")
        filas.append({"criterio": c, "n": len(ya), "acuerdo_pct": round((ya == yb).mean() * 100, 1),
                      "kappa": round(kappa, 3), "defectos_A": int(ya.sum()), "defectos_B": int(yb.sum())})
        for _, f in comunes[ya != yb].iterrows():
            desac.append({"id": f["id"], "historia": f["historia"], "criterio": c,
                          "A": int(f[f"{c}_A"]), "B": int(f[f"{c}_B"]), "consenso": None, "nota": None})
    tabla = pd.DataFrame(filas)
    print(tabla.to_string(index=False))
    print("\nInterpretacion (Landis y Koch): <0.20 leve, 0.21-0.40 aceptable, 0.41-0.60 moderado, "
          "0.61-0.80 sustancial, >0.80 casi perfecto.")

    C.DIR_RESULTADOS.mkdir(exist_ok=True)
    ruta_k = C.DIR_RESULTADOS / f"kappa_{args.hoja.lower()}.csv"
    if ruta_k.exists() and not args.recalcular:
        print(f"\n{ruta_k.name} ya existe; no se sobrescribe (usa --recalcular si corresponde).")
    else:
        tabla.to_csv(ruta_k, index=False)
        print(f"\nGuardado {ruta_k.relative_to(C.RAIZ)}")
    pd.DataFrame(desac, columns=["id", "historia", "criterio", "A", "B", "consenso", "nota"]).to_excel(ruta_desac, index=False)
    print(f"{len(desac)} desacuerdos en {ruta_desac.relative_to(C.RAIZ)}. Completen la columna 'consenso' (0/1).")


if __name__ == "__main__":
    main()
