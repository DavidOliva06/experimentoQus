"""Paso 1: selecciona proyectos, muestrea historias y genera las planillas de anotacion.

Uso:  python 01_muestreo.py
Entrada: datos/crudos/*.txt  (coleccion de Dalpiaz, una historia por linea)
Salida:  datos/historias.csv, datos/calibracion.csv,
         anotacion/anotador_A.xlsx, anotacion/anotador_B.xlsx,
         aqusa/entrada/<proyecto>.txt
"""
import random
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import config as C
from comun import leer_historias_txt, plantilla_predominante


def elegir_proyectos(disponibles: dict[str, list[str]], rng: random.Random):
    validos = sorted(n for n, h in disponibles.items() if len(h) >= C.MIN_HISTORIAS_PROYECTO)
    if C.PROYECTOS_EVALUACION and C.PROYECTO_CALIBRACION:
        for n in C.PROYECTOS_EVALUACION + [C.PROYECTO_CALIBRACION]:
            if n not in disponibles:
                sys.exit(f"No encuentro {n} en datos/crudos/")
        return list(C.PROYECTOS_EVALUACION), C.PROYECTO_CALIBRACION
    if len(validos) < C.N_PROYECTOS_EVALUACION + 1:
        sys.exit(f"Se necesitan al menos {C.N_PROYECTOS_EVALUACION + 1} archivos con "
                 f">= {C.MIN_HISTORIAS_PROYECTO} historias en datos/crudos/ (hay {len(validos)}).")
    elegidos = rng.sample(validos, C.N_PROYECTOS_EVALUACION + 1)
    return sorted(elegidos[:-1]), elegidos[-1]


def escribir_planilla(ruta, hojas: dict[str, pd.DataFrame]):
    wb = Workbook()
    wb.remove(wb.active)
    gris = PatternFill("solid", fgColor="DDDDDD")
    for nombre, df in hojas.items():
        ws = wb.create_sheet(nombre)
        columnas = ["id", "proyecto", "plantilla_proyecto", "historia"] + C.CLAVES + ["comentario"]
        ws.append(columnas)
        for _, f in df.iterrows():
            ws.append([f["id"], f["proyecto"], f["plantilla"], f["historia"]] + [None] * len(C.CLAVES) + [None])
        for celda in ws[1]:
            celda.font = Font(bold=True)
            celda.fill = gris
            celda.alignment = Alignment(wrap_text=True, vertical="center")
        anchos = {"A": 9, "B": 16, "C": 30, "D": 70}
        for col, ancho in anchos.items():
            ws.column_dimensions[col].width = ancho
        for i in range(len(C.CLAVES) + 1):
            letra = ws.cell(row=1, column=5 + i).column_letter
            ws.column_dimensions[letra].width = 13 if i < len(C.CLAVES) else 40
        for fila in ws.iter_rows(min_row=2, max_col=4):
            for celda in fila:
                celda.alignment = Alignment(wrap_text=True, vertical="top")
        dv = DataValidation(type="whole", operator="between", formula1="0", formula2="1",
                            showErrorMessage=True, errorTitle="Valor no valido",
                            error="Escribe 1 si hay defecto o 0 si no lo hay.")
        ws.add_data_validation(dv)
        ini = ws.cell(row=2, column=5).coordinate
        fin = ws.cell(row=max(len(df) + 1, 2), column=4 + len(C.CLAVES)).coordinate
        dv.add(f"{ini}:{fin}")
        ws.freeze_panes = "E2"
    wb.save(ruta)


def main():
    rng = random.Random(C.SEMILLA)
    archivos = sorted(C.DIR_CRUDOS.glob("*.txt"))
    if not archivos:
        sys.exit("Coloca los .txt del dataset de Dalpiaz en datos/crudos/ (ver README).")
    disponibles = {a.name: leer_historias_txt(a) for a in archivos}
    evaluacion, calibracion = elegir_proyectos(disponibles, rng)

    filas = []
    for p, nombre in enumerate(evaluacion, start=1):
        historias = disponibles[nombre]
        indices = sorted(rng.sample(range(len(historias)), C.N_POR_PROYECTO))
        muestra = [historias[i] for i in indices]
        plantilla = plantilla_predominante(muestra)
        for k, (i, h) in enumerate(zip(indices, muestra), start=1):
            filas.append({"id": f"P{p}-{k:02d}", "proyecto": f"P{p}", "archivo": nombre,
                          "linea_original": i + 1, "plantilla": plantilla, "historia": h})
    historias = pd.DataFrame(filas)

    cal = disponibles[calibracion]
    idx = sorted(rng.sample(range(len(cal)), C.N_CALIBRACION))
    muestra_cal = [cal[i] for i in idx]
    plantilla_cal = plantilla_predominante(muestra_cal)
    calib = pd.DataFrame([{"id": f"K-{k:02d}", "proyecto": "K", "archivo": calibracion,
                           "linea_original": i + 1, "plantilla": plantilla_cal, "historia": h}
                          for k, (i, h) in enumerate(zip(idx, muestra_cal), start=1)])

    # Submuestra estratificada para el segundo anotador
    n_proy = len(evaluacion)
    cuotas = [C.N_SUBMUESTRA_B // n_proy + (1 if j < C.N_SUBMUESTRA_B % n_proy else 0) for j in range(n_proy)]
    sub_ids = []
    for (proy, grupo), cuota in zip(historias.groupby("proyecto", sort=True), cuotas):
        sub_ids += rng.sample(list(grupo["id"]), cuota)
    sub = historias[historias["id"].isin(sub_ids)]

    C.DIR_DATOS.mkdir(exist_ok=True)
    C.DIR_ANOTACION.mkdir(exist_ok=True)
    historias.to_csv(C.DIR_DATOS / "historias.csv", index=False)
    calib.to_csv(C.DIR_DATOS / "calibracion.csv", index=False)
    escribir_planilla(C.DIR_ANOTACION / "anotador_A.xlsx", {"Calibracion": calib, "Evaluacion": historias})
    escribir_planilla(C.DIR_ANOTACION / "anotador_B.xlsx", {"Calibracion": calib, "Evaluacion": sub})

    entrada = C.DIR_AQUSA / "entrada"
    entrada.mkdir(parents=True, exist_ok=True)
    for proy, grupo in historias.groupby("proyecto"):
        (entrada / f"{proy}.txt").write_text("\n".join(grupo["historia"]) + "\n", encoding="utf-8")
    (entrada / "K.txt").write_text("\n".join(calib["historia"]) + "\n", encoding="utf-8")

    print("Proyectos de evaluacion:")
    for p, n in enumerate(evaluacion, start=1):
        print(f"  P{p} = {n}  (plantilla: {historias[historias.proyecto == f'P{p}'].plantilla.iloc[0]})")
    print(f"Proyecto de calibracion: K = {calibracion}")
    print(f"\nCopia esto en config.py para dejar registrada la seleccion:\n"
          f"PROYECTOS_EVALUACION = {evaluacion}\nPROYECTO_CALIBRACION = {calibracion!r}")
    print(f"\nListo: {len(historias)} historias de evaluacion, {len(calib)} de calibracion, "
          f"{len(sub)} para el anotador B.")


if __name__ == "__main__":
    main()
