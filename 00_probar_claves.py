"""Paso 0: prueba que las dos claves funcionan, sin tocar las historias del estudio.

Uso:  python 00_probar_claves.py
Envia una pregunta trivial a cada modelo con su clave y muestra el resultado,
los tokens y el costo equivalente. Gasta una fraccion de centavo en Neon.
"""
import os

import config as C
from comun import cargar_env


def probar_groq(m, clave):
    import httpx
    cuerpo = {"model": m["id"], "temperature": C.TEMPERATURA,
              "messages": [{"role": "user", "content": "Reply only with the word OK."}]}
    r = httpx.post("https://api.groq.com/openai/v1/chat/completions", json=cuerpo, timeout=60,
                   headers={"Authorization": f"Bearer {clave}"})
    if r.status_code != 200:
        print(f"  ERROR {r.status_code}: {r.text[:300]}")
        return
    d = r.json()
    print(f"  OK. Respuesta: {d['choices'][0]['message']['content'].strip()[:40]!r}")
    print(f"  Tokens: {d.get('usage')}")
    for h in ["x-ratelimit-limit-requests", "x-ratelimit-limit-tokens"]:
        if h in r.headers:
            print(f"  {h}: {r.headers[h]}")


def probar(nombre):
    from google import genai
    from google.genai import errors, types
    m = C.MODELOS[nombre]
    clave = os.environ.get(m["api_key_env"], "").strip()
    print(f"\n== {nombre} ({m['id']}) con {m['api_key_env']} ==")
    if not clave or clave.startswith("pega_aqui"):
        print("  Omitido: no hay clave en el archivo .env")
        return
    if m["proveedor"] == "groq":
        probar_groq(m, clave)
        return
    try:
        cliente = genai.Client(api_key=clave)
        r = cliente.models.generate_content(
            model=m["id"], contents="Reply only with the word OK.",
            config=types.GenerateContentConfig(temperature=C.TEMPERATURA,
                                               thinking_config=types.ThinkingConfig(thinking_level=C.NIVEL_RAZONAMIENTO)))
        u = r.usage_metadata
        costo = ((u.prompt_token_count or 0) * m["precio_entrada"]
                 + ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) * m["precio_salida"]) / 1e6
        print(f"  OK. Respuesta: {r.text.strip()!r}")
        print(f"  Tokens: entrada {u.prompt_token_count}, salida {u.candidates_token_count}, "
              f"razonamiento {u.thoughts_token_count}. Costo equivalente: ${costo:.6f}")
    except errors.APIError as e:
        print(f"  ERROR {e.code}: {str(e)[:400]}")
        if e.code == 429:
            print("  -> Limite de solicitudes o cuota agotada. Espera o revisa los limites del proyecto.")
        elif e.code in (400, 403):
            print("  -> Revisa que la clave sea del proyecto correcto y, para Neon, que haya saldo prepago.")
        elif e.code == 404:
            print("  -> El identificador del modelo no existe o no esta disponible para esta clave.")


def main():
    cargar_env()
    a, b = os.environ.get("GEMINI_API_KEY_GRATIS", ""), os.environ.get("GEMINI_API_KEY_PAGO", "")
    if a and a == b and not a.startswith("pega_aqui"):
        print("AVISO: las dos claves son iguales. Deben ser de proyectos distintos.")
    for nombre in C.MODELOS:
        probar(nombre)


if __name__ == "__main__":
    main()
