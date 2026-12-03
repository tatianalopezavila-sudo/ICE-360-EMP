"""Escritura de resultados, tarjeta del modelo y manifiesto de reproducibilidad."""
import json, os, platform, sys
import numpy as np
import pandas as pd
from . import __version__
from .config import hash_config, sha256_archivo
from .indice import CN


def _paquetes():
    import matplotlib, scipy, sklearn
    return {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__,
            'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__, 'so': platform.system()}


def escribir(R, cfg):
    sal = cfg['rutas']['salidas']
    os.makedirs(sal, exist_ok=True)
    C, F, raw, calib, port = R['C'], R['F'], R['raw'], R['calib'], R['port']
    uc = ['u_base', 'u_noche', 'u_manana', 'u_dia', 'u_punta']
    U = R['OK'].groupby('id_service')[uc].sum()
    U = (U.div(U.sum(axis=1), axis=0)*100).round(1)
    hog = []
    for h in C.sort_values('ICE', ascending=False).index:
        r = F.loc[h]
        hog.append({'t': h, 'ice': round(float(C.ICE[h]), 1), 'lo': round(float(C.ice_lo[h]), 1), 'hi': round(float(C.ice_hi[h]), 1),
                    'nivel': C.nivel[h], 'estable': round(float(C.estabilidad[h]), 2), 'estado': C.nivel_estado[h],
                    'c': [round(float(C.loc[h, k]), 0) for k in CN], 'u': U.loc[h].tolist(), 'kwh_dia': round(float(r.kwh_dia), 2),
                    'pico_ratio': round(float(r.pico_ratio), 2), 'base_share': round(float(r.base_share*100), 1), 'R': round(float(raw.R[h]*100), 1),
                    'pf': round(float(r.pf), 3), 'solar': bool(r.solar), 'salud_pago': round(float(r.salud_pago), 0), 'mora_max': int(r.mora_max_dias),
                    'rec': r.rec, 'rec2': r.rec2, 'score': round(float(r.score), 0), 'razon': r.razon,
                    'imp': {k: round(float(v), 1) for k, v in R['IMP'].loc[h, ['kwh_anio', 'kw_punta', 'cop_anio']].items()},
                    'alerta_tecnica': bool(r.alerta_tecnica)})
    J = {'hogares': hog, 'cortes': [round(x, 1) for x in calib['cortes']],
         'pesos': {'experto': calib['prior'].tolist(), 'confiabilidad': calib['rel'].round(2).tolist(), 'final': calib['W'].round(3).tolist()},
         'productos': {a: {'nombre': b, 'que_es': c_} for a, b, c_ in zip(port.codigo, port.producto, port.que_es)},
         'impacto': R['impacto'],
         'validacion': {'confiabilidad': R['confiabilidad'], 'sensibilidad': R['sensibilidad'], 'kendall_min': R['kendall_min'], 'ic': R['ic'],
                        'observado': R['observado'], 'conciliacion': R['conciliacion'], 'modelo': R['modelo'], 'deriva': R['deriva'],
                        'icevspago': R['icevspago'], 'estacional': {'S': round(calib['S'], 3), 'ic90': [round(x, 3) for x in calib['S_ic90']], 'n_hogares': calib['S_n']},
                        'seleccion_modelo': R['seleccion'].to_dict('records')},
         'auditoria': R['auditoria'].astype(str).to_dict('records'), 'reentrenamiento': R['reentrenamiento'].to_dict('records'),
         'tarifa': round(R['tarifa'], 1), 'version': cfg['general']['version']}
    escribir_json(f'{sal}/ice_real.json', J)
    escribir_json(f'{sal}/referencia_congelada.json', {'version': cfg['general']['version'], 'referencia': calib['ref'].a_dict(), 'pesos': calib['W'].tolist(),
                                                       'cortes': calib['cortes'], 'factor_estacional': calib['S'], 'ventanas': cfg['ventanas']})
    card = {'modelo': f"HistGradientBoostingRegressor ({R['modelo_elegido']})", 'version': cfg['general']['version'],
            'uso_previsto': 'Estimar la demanda horaria esperada de un hogar para medir su previsibilidad (C4) y detectar deriva. No se usa para sancionar hogares.',
            'datos_entrenamiento': f"Medidores AMI de {C.shape[0]} hogares hasta {cfg['ventanas']['entrenamiento_hasta']}", 'validacion': 'Origen móvil con 3 pliegues temporales; prueba única en El Niño',
            'seleccion': R['seleccion'].to_dict('records'), 'metricas_test': R['modelo'], 'deriva': R['deriva'],
            'limitaciones': ['22 hogares', 'Sin temperatura local', 'El error horario individual es alto por ruido propio de cada hogar', 'Las cifras de impacto dependen de supuestos'],
            'semilla': cfg['general']['semilla'], 'config_sha256': hash_config(cfg)}
    escribir_json(f'{sal}/tarjeta_modelo.json', card)
    C.join(F[['rec', 'score', 'razon']]).join(R['fin'][['salud_pago']]).round(3).to_csv(f'{sal}/ice_por_hogar.csv')
    R['auditoria'].to_csv(f'{sal}/auditoria_calidad.csv', index=False)
    R['imp_tab'].to_csv(f'{sal}/impacto_escenarios.csv', index=False)
    return manifiesto(cfg, sal)


def _limpio(x):
    """Convierte tipos de numpy y NaN a JSON válido (NaN -> null)."""
    if isinstance(x, dict):
        return {str(k): _limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_limpio(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def escribir_json(ruta, obj):
    with open(ruta, 'w', encoding='utf-8') as f:
        json.dump(_limpio(obj), f, ensure_ascii=False, indent=1)


def manifiesto(cfg, sal):
    d = cfg['rutas']['datos']
    ent = {f: sha256_archivo(f'{d}/{f}') for f in sorted(os.listdir(d)) if f.endswith('.csv')}
    out = {f: sha256_archivo(f'{sal}/{f}') for f in sorted(os.listdir(sal)) if f.endswith(('.json', '.csv')) and f != 'manifiesto.json'}
    m = {'version': cfg['general']['version'], 'semilla': cfg['general']['semilla'], 'config_sha256': hash_config(cfg), 'entradas_sha256': ent, 'salidas_sha256': out, 'entorno': _paquetes()}
    escribir_json(f'{sal}/manifiesto.json', m)
    return m
