"""Paso 5: calcula metricas, pruebas estadisticas y tablas para el articulo.

Uso:  python 05_analisis.py            (usa resultados/llm_<modelo>.jsonl)
      python 05_analisis.py --piloto   (30 historias de calibracion: AQUSA y enfoque B)
      python 05_analisis.py --simulado (usa los logs simulados, para probar)
Salida: resultados/tablas/*.csv y resultados/resumen.xlsx
"""
import warnings
warnings.filterwarnings("ignore", message="Mean of empty slice")
import argparse
import itertools
import random

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, matthews_corrcoef, precision_score, recall_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
from statsmodels.stats.multitest import multipletests

import config as C
from comun import leer_anotacion, leer_jsonl, validar_binario

DIR_T = C.DIR_RESULTADOS / "tablas"


# --------------------------------------------------------------------------
# Construccion de las predicciones de cada enfoque
# --------------------------------------------------------------------------
def cargar_llm(simulado: bool, prefijo: str = "llm_"):
    """Devuelve dict (modelo, enfoque) -> DataFrame [id, rep, criterios...] y la tabla de costos."""
    reps, d2, costos = {}, {}, []
    for modelo in C.MODELOS:
        ruta = C.DIR_RESULTADOS / (f"{prefijo}{modelo}" + ("_simulado" if simulado else "") + ".jsonl")
        regs = leer_jsonl(ruta)
        for r in regs:
            costos.append({k: r.get(k) for k in ["modelo", "enfoque", "tokens_entrada", "tokens_salida",
                                                 "tokens_razonamiento", "costo_equivalente_usd",
                                                 "costo_real_usd", "latencia_s", "error"]})
        ok = [r for r in regs if r.get("error") is None and r.get("respuesta")]
        for enf in C.ENFOQUES_LLM:
            filas = [{"id": r["id"], "rep": r["rep"], **{c: int(r["respuesta"][c]["defecto"]) for c in C.CLAVES},
                      **{f"motivo_{c}": r["respuesta"][c]["motivo"] for c in C.CLAVES}}
                     for r in ok if r["enfoque"] == enf]
            if filas:
                reps[(modelo, enf)] = pd.DataFrame(filas).drop_duplicates(["id", "rep"], keep="last")
        filas = [{"id": r["id"], "criterio": r["criterio"], "rep": r["rep"], "confirma": int(r["respuesta"]["confirma"])}
                 for r in ok if r["enfoque"] == "D2"]
        if filas:
            d2[modelo] = pd.DataFrame(filas)
    return reps, d2, pd.DataFrame(costos)


def voto_mayoritario(df: pd.DataFrame, columnas) -> pd.DataFrame:
    """Defecto si al menos la mitad de las repeticiones validas lo marcan (empate -> defecto)."""
    g = df.groupby("id")[columnas].mean()
    return (g >= 0.5).astype(int).reset_index()


def construir_enfoques(ids, aqusa, reps, d2):
    pred = {"A (AQUSA)": aqusa.set_index("id")[C.COMPARTIDOS]}
    for (modelo, enf), df in reps.items():
        pred[f"{enf} ({modelo})"] = voto_mayoritario(df, C.CLAVES).set_index("id")
    for modelo in C.MODELOS:
        sem = pred.get(f"{C.ENFOQUE_SEMANTICO_HIBRIDO} ({modelo})")
        if sem is None:
            sem = pred.get(f"B ({modelo})")   # p. ej., si el modelo solo corrio el enfoque B
        if sem is None:
            continue
        d1 = pd.concat([pred["A (AQUSA)"], sem[C.SEMANTICOS]], axis=1)
        pred[f"D1 ({modelo})"] = d1[C.CLAVES]
        if modelo in d2:
            conf = d2[modelo].groupby(["id", "criterio"])["confirma"].mean().ge(0.5)
            filtrado = pred["A (AQUSA)"].copy()
            for (i, c), v in conf.items():
                if not v and i in filtrado.index:
                    filtrado.loc[i, c] = 0
            pred[f"D2 ({modelo})"] = pd.concat([filtrado, sem[C.SEMANTICOS]], axis=1)[C.CLAVES]
    pred = {k: v.reindex(ids) for k, v in pred.items()}
    for k, v in pred.items():
        faltan = int(v.isna().any(axis=1).sum())
        if faltan:
            print(f"AVISO: {k} no tiene prediccion para {faltan} historias (corrida incompleta). "
                  f"Se compara solo sobre las historias evaluadas; el bootstrap lo omite.")
    return pred


# --------------------------------------------------------------------------
# Metricas
# --------------------------------------------------------------------------
def metricas(ref, pred):
    filas = []
    for enfoque, p in pred.items():
        for c in C.CLAVES:
            if c not in p.columns or p[c].isna().all():
                continue
            m = p[c].notna()
            y, yhat = ref.loc[m, c].astype(int), p.loc[m, c].astype(int)
            filas.append({"enfoque": enfoque, "criterio": c, "categoria": C.CATEGORIA[c], "n": int(m.sum()),
                          "positivos_ref": int(y.sum()), "TP": int(((y == 1) & (yhat == 1)).sum()),
                          "FP": int(((y == 0) & (yhat == 1)).sum()), "FN": int(((y == 1) & (yhat == 0)).sum()),
                          "TN": int(((y == 0) & (yhat == 0)).sum()),
                          "precision": precision_score(y, yhat, zero_division=0),
                          "exhaustividad": recall_score(y, yhat, zero_division=0),
                          "F1": f1_score(y, yhat, zero_division=0),
                          "MCC": matthews_corrcoef(y, yhat),
                          "kappa_vs_ref": cohen_kappa_score(y, yhat) if y.nunique() > 1 or yhat.nunique() > 1 else np.nan})
    return pd.DataFrame(filas)


def f1_macro(ref, p, criterios):
    cs = [c for c in criterios if c in p.columns and p[c].notna().all()]
    if not cs:
        return np.nan
    return np.mean([f1_score(ref[c], p[c].astype(int), zero_division=0) for c in cs])


GRUPOS = {"compartidos (4)": C.COMPARTIDOS, "semanticos (3)": C.SEMANTICOS, "todos (7)": C.CLAVES}


def bootstrap(ref, pred):
    """IC 95 % del F1 macro por remuestreo de historias (vectorizado con numpy)."""
    rng = np.random.default_rng(C.SEMILLA)
    n = len(ref)
    indices = rng.integers(0, n, size=(C.N_BOOTSTRAP, n))   # mismos remuestreos para todos los enfoques
    filas = []
    for enfoque, p in pred.items():
        for grupo, cs in GRUPOS.items():
            if not all(c in p.columns and p[c].notna().all() for c in cs):
                continue
            base = f1_macro(ref, p, cs)
            f1s = []
            for c in cs:
                y = ref[c].to_numpy().astype(bool)[indices]
                yhat = p[c].to_numpy().astype(int).astype(bool)[indices]
                tp = (y & yhat).sum(axis=1); fp = (~y & yhat).sum(axis=1); fn = (y & ~yhat).sum(axis=1)
                den = 2 * tp + fp + fn
                # F1 no definido (remuestreo sin positivos reales ni predichos) -> NaN, no 0
                f1s.append(np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan))
            muestras = np.nanmean(np.vstack(f1s), axis=0)
            lo, hi = np.nanpercentile(muestras, [2.5, 97.5])
            filas.append({"enfoque": enfoque, "grupo": grupo, "F1_macro": base, "IC95_inf": lo, "IC95_sup": hi})
    return pd.DataFrame(filas)


def prueba_mcnemar(ref, p1, p2, c):
    m = p1[c].notna() & p2[c].notna()          # solo historias evaluadas por ambos enfoques
    a = (p1.loc[m, c].astype(int) == ref.loc[m, c]).to_numpy()
    b = (p2.loc[m, c].astype(int) == ref.loc[m, c]).to_numpy()
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    tabla = [[int((a & b).sum()), n01], [n10, int((~a & ~b).sum())]]
    exacta = (n01 + n10) < 25
    r = mcnemar(tabla, exact=exacta, correction=not exacta)
    return n01, n10, r.pvalue


def comparaciones(ref, pred):
    """Familias de comparaciones por pregunta de investigacion, con correccion de Holm por familia."""
    familias = {"PI1": [], "PI3": []}
    llm = [k for k in pred if k.startswith(("B ", "C "))]
    hib = [k for k in pred if k.startswith(("D1", "D2"))]
    for k in llm:
        for c in C.COMPARTIDOS:
            familias["PI1"].append(("A (AQUSA)", k, c))
    for h in hib:
        modelo = h.split("(")[1]
        # Se omiten las comparaciones identicas por construccion: D1 = A en los criterios
        # compartidos y D1 = D2 = B en los semanticos (inflarian la familia de Holm).
        rivales = [k for k in llm if k.endswith(modelo)] + ([] if h.startswith("D1") else ["A (AQUSA)"])
        for r in rivales:
            for c in C.COMPARTIDOS:
                familias["PI3"].append((h, r, c))
    filas = []
    for fam, comps in familias.items():
        res = []
        for e1, e2, c in comps:
            n01, n10, pv = prueba_mcnemar(ref, pred[e1], pred[e2], c)
            res.append({"familia": fam, "enfoque_1": e1, "enfoque_2": e2, "criterio": c,
                        "solo_1_acierta": n01, "solo_2_acierta": n10, "p": pv})
        if res:
            pvals = [r["p"] for r in res]
            rech, p_holm, _, _ = multipletests(pvals, alpha=C.ALFA, method="holm")
            for r, ph, rj in zip(res, p_holm, rech):
                r["p_holm"] = ph
                r["significativo"] = bool(rj)
            filas += res
    return pd.DataFrame(filas)


def consistencia(reps):
    filas = []
    for (modelo, enf), df in reps.items():
        for c in C.CLAVES:
            tabla = df.pivot_table(index="id", columns="rep", values=c).dropna()
            if tabla.shape[1] < 2 or tabla.empty:
                continue
            identicas = (tabla.nunique(axis=1) == 1).mean() * 100
            datos, _ = aggregate_raters(tabla.astype(int).to_numpy())
            try:
                fk = fleiss_kappa(datos) if datos.shape[1] > 1 else np.nan
            except Exception:
                fk = np.nan
            filas.append({"modelo": modelo, "enfoque": enf, "criterio": c, "historias": len(tabla),
                          "repeticiones": tabla.shape[1], "coincidencia_pct": round(identicas, 1), "kappa_fleiss": fk})
    return pd.DataFrame(filas)


def muestra_errores(ref, pred, reps, historias, n=40):
    rng = random.Random(C.SEMILLA)
    filas = []
    motivos = {}
    for (modelo, enf), df in reps.items():
        motivos[f"{enf} ({modelo})"] = df.groupby("id").first()
    for enfoque, p in pred.items():
        errores = []
        for c in C.CLAVES:
            if c not in p.columns or p[c].isna().all():
                continue
            col = p[c].dropna().astype(int)   # omite historias sin prediccion (corrida incompleta)
            for i in col.index[col != ref.loc[col.index, c]]:
                tipo = "FP" if p.loc[i, c] == 1 else "FN"
                mot = motivos.get(enfoque)
                motivo = mot.loc[i, f"motivo_{c}"] if mot is not None and i in mot.index else ""
                errores.append({"enfoque": enfoque, "id": i, "criterio": c, "tipo_error": tipo,
                                "historia": historias.loc[i, "historia"], "motivo_llm": motivo, "codigo_error": None})
        filas += rng.sample(errores, min(n, len(errores)))
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulado", action="store_true")
    ap.add_argument("--piloto", action="store_true")
    args = ap.parse_args()
    DIR_T.mkdir(parents=True, exist_ok=True)

    if args.piloto:
        historias = pd.read_csv(C.DIR_DATOS / "calibracion.csv", dtype={"id": str}).set_index("id")
        ruta = C.DIR_DATOS / "calibracion_consenso.csv"
        if not ruta.exists():
            raise SystemExit("Falta datos/calibracion_consenso.csv: ejecuta python 02_acuerdo.py --hoja Calibracion --congelar")
        ref = pd.read_csv(ruta, dtype={"id": str}).set_index("id")[C.CLAVES].astype(int)
        aqusa = pd.read_csv(C.DIR_RESULTADOS / "piloto_aqusa.csv", dtype={"id": str})
        reps, d2, costos = cargar_llm(args.simulado, "piloto_")
        pref = "piloto_"
    else:
        historias = pd.read_csv(C.DIR_DATOS / "historias.csv", dtype={"id": str}).set_index("id")
        ref = pd.read_csv(C.DIR_DATOS / "referencia.csv", dtype={"id": str}).set_index("id")[C.CLAVES].astype(int)
        aqusa = pd.read_csv(C.DIR_RESULTADOS / "aqusa.csv", dtype={"id": str})
        reps, d2, costos = cargar_llm(args.simulado)
        pref = ""
    if not reps:
        raise SystemExit("No hay resultados de LLM. Ejecuta primero 04_llm.py.")
    pred = construir_enfoques(ref.index, aqusa, reps, d2)

    met = metricas(ref, pred)
    boot = bootstrap(ref, pred)
    comp = comparaciones(ref, pred) if not args.piloto else pd.DataFrame(
        columns=["familia", "enfoque_1", "enfoque_2", "criterio", "solo_1_acierta", "solo_2_acierta", "p", "p_holm", "significativo"])
    cons = consistencia(reps)
    errs = muestra_errores(ref, pred, reps, historias)
    resumen_costos = (costos.groupby(["modelo", "enfoque"])
                      .agg(llamadas=("modelo", "size"), errores=("error", lambda s: s.notna().sum()),
                           respuestas_invalidas=("error", lambda s: s.fillna("").str.startswith("formato").sum()),
                           tokens_entrada=("tokens_entrada", "sum"), tokens_salida=("tokens_salida", "sum"),
                           tokens_razonamiento=("tokens_razonamiento", "sum"),
                           costo_equivalente_usd=("costo_equivalente_usd", "sum"),
                           costo_real_usd=("costo_real_usd", "sum"), latencia_media_s=("latencia_s", "mean"))
                      .reset_index())
    prevalencia = ref.sum().rename("defectos").to_frame().assign(pct=lambda d: (d["defectos"] / len(ref) * 100).round(1))

    salidas = {"metricas_por_criterio": met, "f1_macro_ic95": boot, "mcnemar_holm": comp,
               "consistencia": cons, "costos": resumen_costos, "prevalencia_referencia": prevalencia.reset_index(names="criterio"),
               "errores_para_codificar": errs}
    for nombre, df in salidas.items():
        df.to_csv(DIR_T / f"{pref}{nombre}.csv", index=False)
    with pd.ExcelWriter(C.DIR_RESULTADOS / f"{pref}resumen.xlsx") as xw:
        for nombre, df in salidas.items():
            df.to_excel(xw, sheet_name=nombre[:31], index=False)

    pd.set_option("display.width", 160)
    print("F1 macro con IC 95 %:")
    print(boot.round(3).to_string(index=False))
    print(f"\nComparaciones significativas tras Holm: {int(comp['significativo'].sum()) if len(comp) else 0} de {len(comp)}")
    print("\nCostos:")
    print(resumen_costos.round(4).to_string(index=False))
    print("\nMetricas por criterio:")
    print(met[["enfoque", "criterio", "positivos_ref", "TP", "FP", "FN", "TN", "precision", "exhaustividad", "F1", "MCC"]].round(2).to_string(index=False))
    if len(comp):
        print("\nMcNemar (solo_1 / solo_2 = historias que solo acierta cada enfoque):")
        print(comp[["familia", "enfoque_1", "enfoque_2", "criterio", "solo_1_acierta", "solo_2_acierta", "p", "p_holm"]].round(4).to_string(index=False))
    if len(cons):
        print("\nConsistencia entre repeticiones:")
        print(cons.round(3).to_string(index=False))
    print("\nPrevalencia de defectos en la referencia:")
    print(prevalencia.to_string())
    print("\nAlertas de AQUSA por criterio (historias marcadas):")
    print(pred["A (AQUSA)"].sum().astype(int).to_string())
    ruta_k = C.DIR_RESULTADOS / f"kappa_{'Calibracion' if args.piloto else 'Evaluacion'}.csv"
    if ruta_k.exists():
        print(f"\nAcuerdo entre anotadores antes del consenso ({ruta_k.name}):")
        print(pd.read_csv(ruta_k).round(3).to_string(index=False))
    print(f"\nTablas en {DIR_T.relative_to(C.RAIZ)} y resumen en resultados/{pref}resumen.xlsx")


if __name__ == "__main__":
    main()
