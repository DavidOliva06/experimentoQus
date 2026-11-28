"""Paso 4: evalua las historias con los modelos Gemini (enfoques B, C y D2).

Uso:
  python 04_llm.py --modelo hydrogen --enfoque B --piloto     piloto: 30 historias de calibracion x 3 rep.
  python 04_llm.py --modelo hydrogen --enfoque B              corrida completa (150 historias x 3 rep.)
  python 04_llm.py --modelo neon --enfoque C
  python 04_llm.py --modelo neon --enfoque D2                 el LLM revisa las alertas de AQUSA
  Agrega --simulado para probar todo el flujo sin llamar a la API.

Cada llamada se guarda en resultados/llm_<modelo>.jsonl (o piloto_<modelo>.jsonl).
Si el proceso se corta (limite diario, red, presupuesto), vuelve a ejecutar el mismo
comando: retoma donde se quedo.
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import pandas as pd
from pydantic import BaseModel, create_model

import config as C
from comun import cargar_env, leer_anotacion, leer_jsonl, validar_binario


class Juicio(BaseModel):
    defecto: bool
    motivo: str


Evaluacion = create_model("Evaluacion", **{c: (Juicio, ...) for c in C.CLAVES})


class Revision(BaseModel):
    confirma: bool
    motivo: str


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
def instruccion_evaluacion() -> str:
    definiciones = "\n".join(f"- {c[0]}: {c[3]}" for c in C.CRITERIOS)
    return (
        "You are an expert requirements engineer reviewing the quality of agile user stories "
        "according to the Quality User Story (QUS) framework.\n\n"
        "Evaluate the given user story against each of the following criteria independently:\n"
        f"{definiciones}\n\n"
        "Rules:\n"
        "- For each criterion, set \"defecto\" to true if the story VIOLATES the criterion, false otherwise.\n"
        "- Judge each criterion on its own; a story may have several defects or none.\n"
        "- For 'uniforme', compare the story with the predominant template of its project, which is given.\n"
        "- When \"defecto\" is true, write in \"motivo\" a reason of at most 15 words; otherwise leave \"motivo\" empty.\n"
        "- Answer only with the requested JSON object."
    )


def instruccion_revision() -> str:
    definiciones = "\n".join(f"- {c[0]}: {c[3]}" for c in C.CRITERIOS if c[0] in C.COMPARTIDOS)
    return (
        "You are an expert requirements engineer. A rule-based tool (AQUSA) flagged a possible quality "
        "defect in an agile user story. Decide whether the story really violates the indicated criterion "
        "of the Quality User Story (QUS) framework.\n\n"
        f"Criteria definitions:\n{definiciones}\n\n"
        "Set \"confirma\" to true if the defect is real, false if it is a false alarm. "
        "Give in \"motivo\" a reason of at most 15 words. Answer only with the requested JSON object."
    )


def bloque_ejemplos(ejemplos: pd.DataFrame) -> str:
    partes = ["Examples of evaluated user stories (only the defect flags are shown):"]
    for _, f in ejemplos.iterrows():
        banderas = {c: bool(int(f[c])) for c in C.CLAVES}
        partes.append(f"Project template: {f['plantilla_proyecto']}\nUser story: \"{f['historia']}\"\n"
                      f"Defects: {json.dumps(banderas)}")
    return "\n\n".join(partes)


def elegir_ejemplos() -> pd.DataFrame:
    """Selecciona ejemplos de la calibracion (etiquetas de consenso): al menos un caso con
    defecto por criterio y dos historias sin defectos. Determinista con SEMILLA."""
    ruta = C.DIR_DATOS / "calibracion_consenso.csv"
    if not ruta.exists():
        sys.exit("El enfoque C necesita datos/calibracion_consenso.csv. Ejecuta antes:\n"
                 "  python 02_acuerdo.py --hoja Calibracion --congelar")
    cal = pd.read_csv(ruta, dtype={"id": str})
    rng = random.Random(C.SEMILLA)
    elegidos = []
    for c in C.CLAVES:
        cand = [i for i in cal.index[cal[c] == 1] if i not in elegidos]
        if cand:
            elegidos.append(rng.choice(sorted(cand)))
    limpios = [i for i in cal.index[cal[C.CLAVES].sum(axis=1) == 0] if i not in elegidos]
    elegidos += rng.sample(sorted(limpios), min(2, len(limpios)))
    return cal.loc[sorted(elegidos)]


# --------------------------------------------------------------------------
# Cliente
# --------------------------------------------------------------------------
class Llamador:
    def __init__(self, modelo: str, simulado: bool):
        self.m = C.MODELOS[modelo]
        self.simulado = simulado
        self.usar_razonamiento = True
        self.intervalo = 60.0 / self.m["rpm"]
        self.ultimo = 0.0
        if not simulado:
            clave = os.environ.get(self.m["api_key_env"], "").strip()
            if not clave:
                sys.exit(f"Falta la variable {self.m['api_key_env']} (revisa el archivo .env).")
            if self.m["proveedor"] == "gemini":
                from google import genai
                self.client = genai.Client(api_key=clave)
            else:
                self.clave = clave

    def _config(self, sistema, esquema):
        from google.genai import types
        kw = dict(system_instruction=sistema, temperature=C.TEMPERATURA,
                  response_mime_type="application/json", response_schema=esquema)
        if self.usar_razonamiento:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=C.NIVEL_RAZONAMIENTO)
        return types.GenerateContentConfig(**kw)

    def _simular(self, sistema, contenido, esquema):
        rng = random.Random(hash(contenido) % 10**9 + int(time.time() * 1000) % 1000)
        if esquema is Revision:
            obj = {"confirma": rng.random() < 0.6, "motivo": "simulado"}
        else:
            obj = {c: {"defecto": rng.random() < 0.2, "motivo": ""} for c in C.CLAVES}
        tin = (len(sistema) + len(contenido)) // 4
        return json.dumps(obj), tin, 60, 120

    def _llamar_groq(self, sistema, contenido, esquema):
        """API compatible con OpenAI. Modo JSON + forma esperada en la instruccion."""
        import httpx
        forma = (json.dumps({"confirma": True, "motivo": "..."}) if esquema is Revision else
                 json.dumps({c: {"defecto": False, "motivo": ""} for c in C.CLAVES}))
        cuerpo = {"model": self.m["id"], "temperature": C.TEMPERATURA,
                  "response_format": {"type": "json_object"},
                  "messages": [{"role": "system", "content": sistema + "\n\nReturn a JSON object with exactly this shape: " + forma},
                               {"role": "user", "content": contenido}]}
        if "gpt-oss" in self.m["id"]:
            cuerpo["reasoning_effort"] = C.NIVEL_RAZONAMIENTO
        for intento in range(C.MAX_REINTENTOS):
            espera = self.intervalo - (time.time() - self.ultimo)
            if espera > 0:
                time.sleep(espera)
            self.ultimo = time.time()
            try:
                r = httpx.post("https://api.groq.com/openai/v1/chat/completions", json=cuerpo, timeout=120,
                               headers={"Authorization": f"Bearer {self.clave}"})
            except httpx.HTTPError:
                time.sleep(min(300, 10 * 2 ** intento))
                continue
            if r.status_code == 200:
                d = r.json()
                u = d.get("usage", {})
                razon = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
                salida = (u.get("completion_tokens", 0) or 0) - razon
                return d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0) or 0, salida, razon
            texto = r.text[:500]
            if r.status_code == 429:
                if "per day" in texto.lower() or "(tpd)" in texto.lower() or "(rpd)" in texto.lower():
                    raise CuotaDiaria(texto)
                time.sleep(min(300, float(r.headers.get("retry-after", 10 * 2 ** intento))))
                continue
            if r.status_code >= 500:
                time.sleep(min(300, 10 * 2 ** intento))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {texto}")
        raise RuntimeError("Se agotaron los reintentos.")

    def llamar(self, sistema, contenido, esquema):
        """Devuelve (texto, tokens_entrada, tokens_salida, tokens_razonamiento)."""
        if self.simulado:
            return self._simular(sistema, contenido, esquema)
        if self.m["proveedor"] == "groq":
            return self._llamar_groq(sistema, contenido, esquema)
        from google.genai import errors
        for intento in range(C.MAX_REINTENTOS):
            espera = self.intervalo - (time.time() - self.ultimo)
            if espera > 0:
                time.sleep(espera)
            self.ultimo = time.time()
            try:
                r = self.client.models.generate_content(model=self.m["id"], contents=contenido,
                                                        config=self._config(sistema, esquema))
                u = r.usage_metadata
                return (r.text, u.prompt_token_count or 0, u.candidates_token_count or 0,
                        u.thoughts_token_count or 0)
            except errors.ClientError as e:
                msg = str(e)
                if e.code == 429:
                    if "day" in msg.lower() or "perday" in msg.lower().replace("_", ""):
                        raise CuotaDiaria(msg)
                    time.sleep(min(300, 10 * 2 ** intento))
                    continue
                if e.code == 400 and "think" in msg.lower() and self.usar_razonamiento:
                    print("  El modelo no acepta thinking_level; se desactiva y se registra.")
                    self.usar_razonamiento = False
                    continue
                raise
            except errors.ServerError:
                time.sleep(min(300, 10 * 2 ** intento))
        raise RuntimeError("Se agotaron los reintentos.")


class CuotaDiaria(Exception):
    pass


def costo(m, tin, tout, tthink):
    return (tin * m["precio_entrada"] + (tout + tthink) * m["precio_salida"]) / 1e6


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True, choices=list(C.MODELOS))
    ap.add_argument("--enfoque", required=True, choices=["B", "C", "D2"])
    ap.add_argument("--piloto", action="store_true")
    ap.add_argument("--simulado", action="store_true")
    ap.add_argument("--reps", type=int, default=None)
    args = ap.parse_args()
    cargar_env()
    m = C.MODELOS[args.modelo]
    reps = args.reps or (C.REPETICIONES if args.piloto else m.get("repeticiones", C.REPETICIONES))

    if not args.piloto and args.enfoque not in m.get("enfoques", ["B", "C", "D2"]):
        sys.exit(f"El enfoque {args.enfoque} no esta activado para {args.modelo} en config.py.")
    if args.piloto and args.enfoque == "C":
        sys.exit("El piloto usa solo el enfoque B: los ejemplos del enfoque C salen de estas mismas historias.")
    if args.piloto:
        hist = pd.read_csv(C.DIR_DATOS / "calibracion.csv", dtype={"id": str})
    else:
        hist = pd.read_csv(C.DIR_DATOS / "historias.csv", dtype={"id": str})
    nombre_log = ("piloto_" if args.piloto else "llm_") + args.modelo + ("_simulado" if args.simulado else "") + ".jsonl"
    ruta_log = C.DIR_RESULTADOS / nombre_log
    C.DIR_RESULTADOS.mkdir(exist_ok=True)
    previos = leer_jsonl(ruta_log)
    hechos = {(r["enfoque"], r["id"], r.get("criterio", ""), r.get("subtipo", ""), r["rep"])
              for r in previos if r.get("error") is None}
    gastado = sum(r.get("costo_real_usd", 0) for r in previos)

    # Elementos a evaluar
    if args.enfoque in ("B", "C"):
        sistema = instruccion_evaluacion()
        esquema = Evaluacion
        prefijo = bloque_ejemplos(elegir_ejemplos()) + "\n\nNow evaluate this user story.\n" if args.enfoque == "C" else ""
        items = [{"id": f["id"], "criterio": "", "subtipo": "",
                  "contenido": prefijo + f"Project template: {f['plantilla']}\nUser story: \"{f['historia']}\""}
                 for _, f in hist.iterrows()]
    else:
        if args.piloto:
            sys.exit("El piloto se hace con el enfoque B.")
        al = pd.read_csv(C.DIR_RESULTADOS / "aqusa_alertas.csv", dtype={"id": str})
        al = al[al["criterio"].isin(C.COMPARTIDOS)].drop_duplicates(["id", "criterio", "subtipo"])
        plant = dict(zip(hist["id"], hist["plantilla"]))
        sistema, esquema = instruccion_revision(), Revision
        items = [{"id": f["id"], "criterio": f["criterio"], "subtipo": f["subtipo"],
                  "contenido": (f"Project template: {plant[f['id']]}\nUser story: \"{f['historia']}\"\n"
                                f"Flagged criterion: {f['criterio']}\nAQUSA defect: {f['tipo']}.{f['subtipo']}\n"
                                f"AQUSA message: {f['mensaje']}")} for _, f in al.iterrows()]

    pendientes = [(rep, it) for rep in range(1, reps + 1) for it in items
                  if (args.enfoque, it["id"], it["criterio"], it["subtipo"], rep) not in hechos]
    print(f"{args.modelo} / enfoque {args.enfoque}: {len(pendientes)} llamadas pendientes "
          f"de {len(items) * reps}. Gastado hasta ahora: ${gastado:.2f}")
    if not pendientes:
        return

    llamador = Llamador(args.modelo, args.simulado)
    t_ini = time.time()
    with ruta_log.open("a", encoding="utf-8") as log:
        for n, (rep, it) in enumerate(pendientes, start=1):
            if m["limite_usd"] is not None and gastado >= m["limite_usd"]:
                print(f"Presupuesto alcanzado (${gastado:.2f}). Detenido.")
                break
            reg = {"modelo": args.modelo, "modelo_id": m["id"], "enfoque": args.enfoque, "id": it["id"],
                   "criterio": it["criterio"], "subtipo": it["subtipo"], "rep": rep,
                   "fecha": datetime.now(timezone.utc).isoformat(), "temperatura": C.TEMPERATURA,
                   "nivel_razonamiento": C.NIVEL_RAZONAMIENTO if llamador.usar_razonamiento else None,
                   "simulado": args.simulado, "error": None}
            t0 = time.time()
            try:
                texto, tin, tout, tth = llamador.llamar(sistema, it["contenido"], esquema)
                reg.update(latencia_s=round(time.time() - t0, 2), tokens_entrada=tin, tokens_salida=tout,
                           tokens_razonamiento=tth, crudo=texto)
                reg["costo_equivalente_usd"] = round(costo(m, tin, tout, tth), 6)
                reg["costo_real_usd"] = 0.0 if (m["gratis"] or args.simulado) else reg["costo_equivalente_usd"]
                try:
                    reg["respuesta"] = esquema.model_validate_json(texto).model_dump()
                except Exception as e:  # respuesta fuera de formato
                    reg["error"] = f"formato: {e}"[:300]
                gastado += reg["costo_real_usd"]
            except CuotaDiaria as e:
                print(f"Cuota diaria agotada: vuelve a ejecutar el mismo comando mañana.\n{str(e)[:300]}")
                break
            except Exception as e:
                reg["error"] = f"{type(e).__name__}: {e}"[:500]
            log.write(json.dumps(reg, ensure_ascii=False) + "\n")
            log.flush()
            if n % 25 == 0 or n == len(pendientes):
                print(f"  {n}/{len(pendientes)}  gastado ${gastado:.2f}  ({time.time() - t_ini:.0f} s)")

    if args.piloto:
        regs = [r for r in leer_jsonl(ruta_log) if r["enfoque"] == args.enfoque and r.get("tokens_entrada")]
        if regs:
            prom = sum(r["costo_equivalente_usd"] for r in regs) / len(regs)
            total = len(pd.read_csv(C.DIR_DATOS / "historias.csv")) * m.get("repeticiones", C.REPETICIONES) * prom
            tok = sum(r["tokens_entrada"] + r["tokens_salida"] + r["tokens_razonamiento"] for r in regs) / len(regs)
            print(f"Tokens medios por llamada: {tok:.0f}; enfoque {args.enfoque} completo: "
                  f"{tok * len(pd.read_csv(C.DIR_DATOS / 'historias.csv')) * m.get('repeticiones', C.REPETICIONES):,.0f} tokens")
            errores = sum(1 for r in regs if r["error"])
            print(f"\nPILOTO {args.modelo}/{args.enfoque}: costo medio por llamada ${prom:.5f}; "
                  f"proyeccion de la corrida completa: ${total:.2f}; respuestas con error de formato: {errores}")


if __name__ == "__main__":
    main()
