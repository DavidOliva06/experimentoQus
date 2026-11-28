"""Configuracion central del experimento.

Todo lo que cambia el diseno del estudio esta aqui, para que quede registrado
en el repositorio y se pueda reportar en el articulo.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DIR_CRUDOS = RAIZ / "datos" / "crudos"          # archivos .txt de Mendeley (Dalpiaz)
DIR_DATOS = RAIZ / "datos"
DIR_ANOTACION = RAIZ / "anotacion"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_AQUSA = RAIZ / "aqusa"

# --------------------------------------------------------------------------
# Muestreo
# --------------------------------------------------------------------------
SEMILLA = 2026
N_POR_PROYECTO = 25          # historias por proyecto de evaluacion
N_CALIBRACION = 30           # historias del proyecto de calibracion (tambien son el piloto)
N_SUBMUESTRA_B = 50          # historias que anota el segundo anotador
MIN_HISTORIAS_PROYECTO = 40  # solo se consideran conjuntos con al menos este tamano

# Nombres de archivo (sin ruta) de los 6 conjuntos de evaluacion y el de
# calibracion. Si se dejan vacios, 01_muestreo.py los elige al azar con SEMILLA
# y los imprime para que queden registrados aqui.
PROYECTOS_EVALUACION = ['g05-openspending.txt', 'g12-camperplus.txt', 'g16-mis.txt', 'g23-archivesspace.txt', 'g26-racdam.txt', 'g28-zooniverse.txt']
PROYECTO_CALIBRACION = 'g19-alfred.txt'
N_PROYECTOS_EVALUACION = 6

# --------------------------------------------------------------------------
# Criterios de QUS evaluados (clave, nombre en espanol, categoria, definicion
# en ingles para el prompt). La guia de anotacion usa las mismas definiciones.
# --------------------------------------------------------------------------
CRITERIOS = [
    ("bien_formada", "Bien formada", "sintactico",
     "Well-formed: the user story includes at least a role and a means (the "
     "feature the user wants). The ends (rationale) is optional."),
    ("atomica", "Atómica", "sintactico",
     "Atomic: the user story expresses a requirement for exactly one feature. "
     "It is a defect when the story combines two or more features, typically "
     "joined by 'and', 'or', '&', '/' or commas."),
    ("minima", "Mínima", "sintactico",
     "Minimal: the user story contains nothing more than role, means and ends. "
     "It is a defect when it adds extra information such as text in brackets, "
     "notes, examples, additional sentences or explanations."),
    ("conceptualmente_correcta", "Conceptualmente correcta", "semantico",
     "Conceptually sound: the means expresses a feature and the ends expresses "
     "a rationale for it. It is a defect when the ends contains another feature "
     "or a dependency instead of a reason, or when the means is not a feature "
     "(e.g., it states a goal or a rationale). If there is no ends, judge only "
     "the means."),
    ("orientada_problema", "Orientada al problema", "semantico",
     "Problem-oriented: the user story specifies only the problem (what the "
     "user needs), not the solution. It is a defect when it prescribes "
     "implementation or design details (specific technologies, UI widgets, "
     "database tables, algorithms)."),
    ("no_ambigua", "No ambigua", "semantico",
     "Unambiguous: the user story avoids terms or abstractions that can be "
     "interpreted in more than one way. It is a defect when it contains vague "
     "or subjective terms (e.g., 'fast', 'easy', 'user-friendly', 'etc.', "
     "'appropriate'), unclear references, or superclass terms that hide which "
     "specific object is meant."),
    ("uniforme", "Uniforme", "pragmatico",
     "Uniform: the user story follows the same template as the majority of the "
     "user stories in its project (the predominant template is given). It is a "
     "defect when it uses a different template or wording structure."),
]
CLAVES = [c[0] for c in CRITERIOS]
NOMBRES = {c[0]: c[1] for c in CRITERIOS}
CATEGORIA = {c[0]: c[2] for c in CRITERIOS}
COMPARTIDOS = ["bien_formada", "atomica", "minima", "uniforme"]   # los cubre AQUSA
SEMANTICOS = ["conceptualmente_correcta", "orientada_problema", "no_ambigua"]

# Correspondencia entre los tipos de defecto de AQUSA y nuestros criterios.
# 'unique' queda fuera del alcance (compara historias entre si).
AQUSA_A_CRITERIO = {
    "well_formed": "bien_formada",
    "well_formed_content": "bien_formada",
    "atomic": "atomica",
    "minimal": "minima",
    "uniform": "uniforme",
}

# --------------------------------------------------------------------------
# Modelos (Gemini API, Google AI Studio)
# Precios por millon de tokens (USD), verificados el 25/11/2026. Revisarlos en
# https://ai.google.dev/pricing antes de ejecutar.
# --------------------------------------------------------------------------
MODELOS = {
    "hydrogen": {
        "proveedor": "gemini",
        "id": "gemini-4-hydrogen",
        "api_key_env": "GEMINI_API_KEY_GRATIS",  # proyecto SIN facturacion
        "precio_entrada": 1.50,
        "precio_salida": 7.50,                    # el razonamiento se cobra como salida
        "gratis": True,                           # capa gratuita: costo real 0
        "rpm": 10,                                # ritmo conservador; ajustar a tu limite real
        "limite_usd": None,
    },
    "neon": {   # requiere prepago en Google AI Studio; no se usa si no hay clave
        "proveedor": "gemini",
        "id": "gemini-4-neon",
        "api_key_env": "GEMINI_API_KEY_PAGO",     # proyecto CON facturacion
        "precio_entrada": 3.00,
        "precio_salida": 15.00,
        "gratis": False,
        "rpm": 30,
        "limite_usd": 9.50,                       # se detiene antes de pasar los creditos
    },
    # Modelos de pesos abiertos en la capa gratuita de Groq (https://console.groq.com).
    # Precios: solo para el costo equivalente que se reporta; en la capa gratuita no se cobra.
    "gptoss120b": {
        "proveedor": "groq",
        "id": "openai/gpt-oss-120b",
        "api_key_env": "GROQ_API_KEY",
        "precio_entrada": 0.15,
        "precio_salida": 0.60,
        "gratis": True,
        "rpm": 5,          # limite real (capa gratuita): 8000 tokens/min, 1000 solicitudes/dia, 200 000 tokens/dia
        "limite_usd": None,
        "repeticiones": 1,  # corrida completa con 1 repeticion por el tope diario; el piloto usa REPETICIONES
        "enfoques": ["B", "C", "D2"],  # si falta tiempo: ["B", "D2"] (los hibridos usan entonces B)
    },
}

TEMPERATURA = 1.0            # Google recomienda no bajarla en modelos con razonamiento
NIVEL_RAZONAMIENTO = "low"   # low | medium | high
REPETICIONES = 3            # por defecto; un modelo puede fijar las suyas en MODELOS
MAX_REINTENTOS = 6

ENFOQUES_LLM = ["B", "C"]    # B = sin ejemplos, C = con pocos ejemplos; D2 aparte
ENFOQUE_SEMANTICO_HIBRIDO = "C"   # enfoque LLM que aporta los criterios semanticos a D1/D2
N_BOOTSTRAP = 1000
ALFA = 0.05
