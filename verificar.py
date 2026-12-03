"""Compara las salidas generadas con las de referencia entregadas (hash o, si cambió el entorno, tolerancia numérica).
Uso:  python verificar.py"""
import json, sys
import pandas as pd

ref = json.load(open('manifiesto_referencia.json'))
act = json.load(open('salidas/manifiesto.json'))
ok = all(ref['salidas_sha256'].get(k) == v for k, v in act['salidas_sha256'].items())
print('Hashes idénticos a la referencia:', ok)
if not ok:
    a = pd.read_csv('salidas/ice_por_hogar.csv', index_col=0)
    b = pd.read_csv('referencia_ice_por_hogar.csv', index_col=0)
    dif = (a.ICE - b.ICE).abs().max()
    print(f'Diferencia máxima del ICE: {dif:.4f} puntos (entorno: {act["entorno"]})')
    ok = dif < 0.05
    print('Dentro de la tolerancia (0,05 puntos):', ok)
sys.exit(0 if ok else 1)
