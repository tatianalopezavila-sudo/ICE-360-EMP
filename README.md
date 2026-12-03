# ICE-360: Índice de Comportamiento Energético frente a El Niño

Hackatón Innóvate Grupo EPM 2026 · Reto: Analítica del Comportamiento Energético del Cliente
22 hogares reales · 249.450 lecturas horarias AMI · facturas, mora y portafolio de productos · versión 2.1.0

## Qué hace

Construye un **Índice de Comportamiento Energético (ICE, 0–100)** por hogar con cinco subíndices, lo clasifica en un nivel y un segmento energético, recomienda un producto del portafolio de EPM con su ahorro en kWh y pesos, y estima el aporte ante El Niño (MW evitados en punta, GWh ahorrados y clientes en riesgo por alza tarifaria).

| Subíndice | Qué mide |
|---|---|
| C1 Eficiencia estructural | Carga permanente frente al consumo |
| C2 Gestión de la punta | Peso del consumo entre 6 y 9 p. m. |
| C3 Respuesta a El Niño | Cambio de consumo frente al esperado |
| C4 Previsibilidad | Error del modelo de demanda horaria |
| C5 Salud técnica | Factor de potencia y calidad eléctrica |

Niveles: Crítico, Vulnerable, Adaptable y Resiliente (percentiles 20/50/80 del portafolio). Un nivel es **confirmado** si se mantiene en al menos el 80 % de las remuestras bootstrap; si no, está **en transición**.

## Resultados principales (salidas v2.1.0)

- **Niveles:** 5 Crítico · 6 Vulnerable · 6 Adaptable · 5 Resiliente (ICE medio 50,0). Solo **6 de 22** están confirmados.
- **Modelo de demanda** (`HistGradientBoostingRegressor`, pérdida Poisson, prueba solo en El Niño, n = 56.505):
  - WAPE horario **33,7 %** (mejor referencia: 36,03 %)
  - WAPE diario **12,49 %**
  - Error en la punta del portafolio **8,25 %**
  - Cobertura del intervalo del 80 %: **77,7 %**
- **Aporte ante El Niño** (extrapolado a 100.000 hogares): con 30 % de adopción, **6,2 GWh** y **0,71 MW** evitados en la punta (rango con 10 % a 50 % de adopción: 2,1–10,3 GWh y 0,24–1,18 MW).
- **Riesgo por alza tarifaria** (escenario del 10 %, no un pronóstico de EPM): **7 de 22** clientes en riesgo (31,8 %; IC 90 %: 18,3–49,4 %).
- **Fichas por cliente:** 22 fichas en Excel y PDF. 11 clientes tienen 0 kWh y/o 0 COP de ahorro porque su producto (prepago, servicio técnico, solar comunitaria o mantener) no reduce energía activa; la justificación está en la hoja `4_Casos_sin_ahorro`.

## Estructura

```
run.py                  Ejecuta el pipeline completo
config.toml             Única fuente de parámetros (fechas, ventanas, pesos, supuestos, semilla)
ice360/                 Paquete de análisis (ver "Estado de la reproducibilidad")
datos-reto/             Bases de EPM (NO incluidas en el repositorio)
salidas/                Resultados generados y entregables
app.py                  Dashboard Streamlit
servidor.py, index.html App web y API (solo biblioteca estándar)
generar_fichas.py       Excel y PDF de fichas desde salidas/ice_real.json
verificar_entradas.py   Compara las bases con los hashes del manifiesto
verificar.py            Compara las salidas con la referencia entregada
ICE_notebook_v2.ipynb   Informe ejecutado
```

## Uso rápido (con lo que hay en este repositorio)

Requiere Python 3.12 (`tomllib` exige 3.11 o superior).

```
pip install -r requirements.txt          # versiones exactas verificadas: requirements-lock.txt
python generar_fichas.py                 # Excel y PDF de las 22 fichas
streamlit run app.py                     # dashboard Streamlit
python servidor.py                       # app web y API en http://localhost:8000
python verificar.py                      # salidas frente a la referencia
```

Estos comandos leen `salidas/ice_real.json` y no necesitan las bases crudas.

## Estado de la reproducibilidad

**Verificado**
- Las 6 bases del reto coinciden con los hashes SHA-256 de `salidas/manifiesto.json` (`python verificar_entradas.py --datos datos-reto`).
- El ICE por hogar de `salidas/` es idéntico a `referencia_ice_por_hogar.csv` (diferencia máxima 0,0000 puntos con `python verificar.py`).
- El hash de `config.toml` coincide con `config_sha256` del manifiesto.

**Pendiente**
- Este repositorio **no incluye** los módulos `ice360/datos.py`, `modelo.py`, `indice.py`, `productos.py`, `reentrenamiento.py` ni `figuras.py`. Por eso `python run.py` y el notebook `ICE_notebook_v2.ipynb` no se pueden volver a ejecutar desde cero con este contenido. Las salidas de `salidas/` provienen de una corrida anterior verificada con esos módulos.
- `ice360/config.py` fue reconstruido a partir de su uso: `hash_config` reproduce el hash original, pero `rng` (semilla + desplazamiento) es una convención inferida.
- Existe una versión anterior autónoma (`ICE_notebook_real.ipynb`) que corre de punta a punta con las bases. Reproduce el WAPE horario (33,7 %) pero no el ICE exacto: el ICE medio difiere unos 2,3 puntos y 4 de 22 hogares cambian de nivel. No se usa para las cifras de este documento.

## Limitaciones

- Solo **22 hogares** y **sin temperatura local**: El Niño se modela por fase (antes o durante), no por clima.
- Con tan pocos hogares, **16 de 22** niveles están "en transición": no deben usarse para decisiones costosas sin más datos.
- El error horario individual es alto por el ruido propio de cada hogar; el modelo aporta en el pico agregado y en el intervalo (cobertura de 77,7 %, algo por debajo del 80 % nominal).
- El ICE no se correlaciona con la salud de pago (ρ = 0,03, p = 0,89): miden aspectos distintos.
- Las cifras de impacto y de riesgo dependen de supuestos (adopción y efectividad por producto, alza del 10 %) y de extrapolar 22 hogares a 100.000. Los supuestos están en `config.toml`.
- El ICE no demuestra por sí solo que un hogar ahorrará en El Niño; eso requiere un episodio completo y clima local.

## Datos y confidencialidad

Los datos de `datos-reto/` son **reservados de Grupo EPM** y no deben subirse a repositorios públicos ni a servicios externos sin aprobación expresa (términos y condiciones, sección 13). Este repositorio no los incluye.

## Licencia

El código se distribuye bajo licencia MIT (ver `LICENSE`). Los datos pertenecen a Grupo EPM. Conforme a los términos del hackatón, los derechos patrimoniales de las soluciones desarrolladas durante el evento se ceden a EPM.

## Contacto

Equipo organizador del hackatón: innovate@fundacionepm.org.co
