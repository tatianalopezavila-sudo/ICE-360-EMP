# ICE-360 v2: Índice de Comportamiento Energético frente a El Niño
Hackatón Innóvate Grupo EPM 2026 · 22 hogares reales · lecturas horarias, facturas, mora y portafolio de productos.

## Replicar en 6 pasos
| # | Comando | Resultado |
|---|---|---|
| 1 | `pip install -r requirements.txt` | Python 3.12 (`tomllib` exige ≥ 3.11). Para las versiones exactas verificadas: `requirements-lock.txt` |
| 2 | Dejar los CSV del reto en `datos-reto/` | ya incluidos: los 5 archivos de `datos-reto.zip` y `portafolio.csv` |
| 3 | `python run.py` | genera `salidas/` en ≈ 1 minuto |
| 4 | `python verificar.py` | compara con `manifiesto_referencia.json` (hash o tolerancia de 0,05 puntos de ICE) |
| 5 | `python -m unittest discover -s tests -v` | 11 pruebas automáticas (no requiere pytest) |
| 6 | `python servidor.py` | API y app en http://localhost:8000 |

## Qué hace cada pieza
| Archivo | Función |
|---|---|
| `config.toml` | **Única** fuente de parámetros: fechas, ventanas, pesos de experto, supuestos de impacto, semilla |
| `ice360/datos.py` | Carga, auditoría (factura triple, voltaje monofásico, días atípicos), conciliación y usos del hogar |
| `ice360/modelo.py` | Modelo de demanda horaria: festivos de Colombia, rezagos sin fuga, selección temporal e intervalos |
| `ice360/indice.py` | Métricas, **referencia congelada**, pesos por confiabilidad, cortes, bootstrap y validación |
| `ice360/productos.py` | Salud de pago, recomendador del portafolio e impacto (kWh, kW en punta, GWh, COP) |
| `ice360/reentrenamiento.py` | Disparadores (evento, PSI, error) y promoción del retador (mejora ≥ 1 %) |
| `ice360/pipeline.py` | `ejecutar(cfg)` y `puntuar_nuevos(...)` (hogares nuevos sin reprocesar el portafolio) |
| `ice360/salida.py` | Archivos de salida, tarjeta del modelo y **manifiesto** (hash de entradas y salidas, versiones) |
| `ICE_notebook_v2.ipynb` | Informe ejecutado que solo llama al paquete |

## Garantías de reproducibilidad
- **Semillas fijas** y un generador aleatorio independiente por tarea: el orden de ejecución no cambia los resultados.
- Dos corridas producen **archivos idénticos** (hashes SHA-256 en `salidas/manifiesto.json`).
- **Sin fuga de información:** las variables solo usan el pasado del hogar (hay una prueba que lo verifica).
- **Hogar nuevo = mismo ICE:** un hogar del portafolio puntuado como si fuera nuevo contra `referencia_congelada.json` da el mismo resultado (prueba automática).
- La **selección del modelo** usa solo datos de entrenamiento; el episodio de El Niño se usa una única vez, para evaluar.

## Salidas (`salidas/`)
`ice_real.json` (todo lo que consume la app) · `ice_por_hogar.csv` · `impacto_escenarios.csv` · `auditoria_calidad.csv` · `referencia_congelada.json` · `tarjeta_modelo.json` · `manifiesto.json` · `figuras/`

## Cambiar de episodio, país o datos
Editar `config.toml` (ventanas, `horas_punta`, `tarifa_cop_kwh`, supuestos de `[impacto]`) y reemplazar los CSV de `datos-reto/`. Para un hogar nuevo: `pipeline.puntuar_nuevos(lecturas_horarias, cfg, R)`.

## Limitaciones (decirlas primero)
- Son **22 hogares** y **no hay temperatura local**: el episodio se modela por fase (antes o durante El Niño).
- Con tan pocos hogares, solo 6 de 22 tienen un nivel *confirmado*; el resto está *en transición*.
- El error horario individual es alto por el ruido propio de cada hogar; el modelo aporta en el pico agregado y en el intervalo.
- El impacto depende de supuestos (portafolio, adopción y efectividad por producto), todos en `config.toml`.
- El ICE no demuestra por sí solo que un hogar ahorrará en El Niño: eso requiere un episodio completo y clima local.

## Licencia y revisión automática
- `LICENSE` (MIT) cubre el código; los datos de `datos-reto/` pertenecen a Grupo EPM.
- `.github/workflows/pruebas.yml` corre las 11 pruebas en cada `push` y publica las salidas como artefacto.
