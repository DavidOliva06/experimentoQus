# Experimento: calidad de historias de usuario con reglas (AQUSA) frente a LLM

Paquete de replicación del artículo *Evaluación de la calidad de historias de usuario basada en reglas frente a LLM: una comparación empírica*.

## Diseño en una tabla

| Elemento | Valor |
|---|---|
| Datos | Colección de Dalpiaz (Mendeley Data, DOI 10.17632/7zbk8zsd8y.2): 6 proyectos × 25 historias = 150; 30 de un séptimo proyecto para calibración y piloto |
| Criterios QUS | bien formada, atómica, mínima, uniforme (AQUSA y LLM); conceptualmente correcta, orientada al problema, no ambigua (solo LLM) |
| Referencia | Anotador A: 150 historias; anotador B: 50 (submuestra estratificada) para el kappa de Cohen; desacuerdos resueltos por consenso |
| Enfoques | A = AQUSA · B = LLM sin ejemplos · C = LLM con pocos ejemplos · D1 = AQUSA + semánticos del LLM · D2 = D1 con el LLM filtrando las alertas de AQUSA |
| Modelos | gemini-4-hydrogen (capa gratuita de Google AI Studio) y openai/gpt-oss-120b (`gptoss120b`, capa gratuita de Groq) |
| Configuración LLM | temperatura 1.0 (valor recomendado por Google), razonamiento `low`, 3 repeticiones, voto mayoritario |
| Análisis | matriz de confusión completa, precisión, exhaustividad, F1 y MCC por criterio; respuestas inválidas; F1 macro con IC 95 % (bootstrap, 1000); McNemar con corrección de Holm; kappa de Fleiss entre repeticiones; costo y tokens |

## Requisitos

- Python 3.10 o superior (probado con 3.13).
- Una clave de Groq (console.groq.com → API Keys; gratis, sin tarjeta) en `GROQ_API_KEY`.
- Claves de Google AI Studio, cada una en un **proyecto distinto**:
  - Proyecto A **sin facturación** → clave para Hydrogen (gratis).
  - Proyecto B **con facturación** (créditos del plan Pro) → clave para Neon.
  - No actives facturación en el proyecto A: al hacerlo pierde la capa gratuita.

```
pip install -r requirements.txt
cp .env.ejemplo .env        # y pega tus dos claves
git clone https://github.com/RELabUU/aqusa-core aqusa/aqusa-core
```

## Pasos

**0. Probar las claves.** Con el archivo `.env` listo:
```
python 00_probar_claves.py
```
Debe responder OK con ambos modelos. No usa ninguna historia del estudio.

**1. Datos.** Descarga el dataset de Mendeley (*Requirements data sets (user stories)*), descomprímelo y copia los archivos `.txt` en `datos/crudos/`.

**2. Muestreo y planillas.**
```
python 01_muestreo.py
```
Copia en `config.py` la lista de proyectos que imprime (queda registrada la selección). Se generan `anotacion/anotador_A.xlsx` y `anotacion/anotador_B.xlsx`.

**3. Calibración (ambos anotadores).** Lean la guía de anotación y anoten por separado la hoja *Calibracion* (30 historias) de su propio archivo. Luego:
```
python 02_acuerdo.py --hoja Calibracion
```
Esto guarda el kappa de la calibración y crea `anotacion/desacuerdos_calibracion.xlsx`, con una fila por cada historia y criterio en que no coincidieron. Reúnanse, revisen cada fila contra la guía y escriban la etiqueta acordada (0 o 1) en la columna `consenso` y el motivo en `nota`. Si un desacuerdo se repite por una regla poco clara, corrijan la guía antes de la anotación del paso 4. Al terminar:
```
python 02_acuerdo.py --hoja Calibracion --congelar
```
Crea `datos/calibracion_consenso.csv`, que usan el piloto y los ejemplos del enfoque C. No edites a mano los archivos de anotación después de este paso.

**Atajo de tiempo.** Las corridas de los modelos (pasos 5 y 7) se pueden lanzar apenas termine la calibración, mientras se hace la anotación del paso 4. Regla: **no abras** `resultados/` hasta terminar de anotar.

**4. Anotación independiente.** Cada anotador completa su hoja *Evaluacion* **sin ver resultados de AQUSA ni de los LLM**. Después:
```
python 02_acuerdo.py                # kappa (se guarda una sola vez) y lista de desacuerdos
# completen la columna 'consenso' en anotacion/desacuerdos_evaluacion.xlsx
python 02_acuerdo.py --congelar     # crea datos/referencia.csv
```

**5. AQUSA.**
```
python 03_aqusa.py
```
La primera vez aplica un parche mínimo de compatibilidad con Python ≥ 3.13 (no cambia las reglas; se comprobó que reproduce el reporte de ejemplo `g14` del repositorio).

**6. Piloto (30 historias de calibración: AQUSA y Hydrogen sin ejemplos).** Requiere la hoja *Calibracion* de `anotador_A.xlsx` con las etiquetas de consenso.
```
python 03_aqusa.py --piloto
python 04_llm.py --modelo hydrogen --enfoque B --piloto
python 04_llm.py --modelo gptoss120b --enfoque B --piloto
python 05_analisis.py --piloto
```
Imprime precisión, exhaustividad, F1 y MCC por criterio, la consistencia entre las 3 repeticiones y la proyección de costo de la corrida completa. Estos son los resultados preliminares del artículo (Sección V.A). 

**7. Corridas completas.** En Groq el límite es de 200 000 tokens por día, así que gpt-oss-120b tarda alrededor de una semana en completar B, C y D2: el script se detiene al agotarlo y retoma al día siguiente con el mismo comando.
```
python 04_llm.py --modelo hydrogen --enfoque B
python 04_llm.py --modelo hydrogen --enfoque C
python 04_llm.py --modelo hydrogen --enfoque D2
python 04_llm.py --modelo gptoss120b --enfoque B
python 04_llm.py --modelo gptoss120b --enfoque C
python 04_llm.py --modelo gptoss120b --enfoque D2
```
Si se corta (límite diario, red o presupuesto), vuelve a ejecutar el mismo comando: retoma donde quedó.

**8. Análisis.**
```
python 05_analisis.py
```
Genera `resultados/resumen.xlsx` y `resultados/tablas/*.csv`. La hoja *errores_para_codificar* trae la muestra de errores para la taxonomía (PI4): completa la columna `codigo_error`.

## Probar sin gastar

Todo el flujo funciona en modo simulado (respuestas aleatorias, sin llamar a la API):
```
python 04_llm.py --modelo hydrogen --enfoque B --simulado
python 05_analisis.py --simulado
```

## Qué registrar para el artículo

- Identificador exacto de cada modelo y fechas de las corridas (quedan en los `.jsonl`).
- Proyectos seleccionados y semilla (`config.py`).
- Kappa por criterio (`resultados/kappa_evaluacion.csv`).
- Versión de aqusa-core (commit) y el parche aplicado.
