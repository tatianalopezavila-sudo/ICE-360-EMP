"""Modelo de demanda horaria por hogar: festivos, rezagos, selección por validación temporal e intervalos."""
import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor

V1 = ['h', 'dow', 'lag24', 'lag168', 'm4w', 'r24', 'nivel']
V_COMPLETO = V1 + ['fest', 'how', 'hw', 'hhm', 'r168', 's24', 'lag48', 'tend']
SPECS = {'base': (V1, {}), 'festivo': (V1 + ['fest'], {}), 'completo': (V_COMPLETO, {}), 'completo_poisson': (V_COMPLETO, {'loss': 'poisson'})}


def festivos_colombia(y0, y1):
    """Festivos de Colombia (Ley Emiliani): fijos, trasladados al lunes y los que dependen de la Pascua."""
    def lunes(d):
        d = pd.Timestamp(d)
        return d if d.dayofweek == 0 else d + pd.Timedelta(days=7 - d.dayofweek)
    f = set()
    for y in range(y0, y1 + 1):
        e = pd.Timestamp(easter(y))
        f |= {pd.Timestamp(y, m, d) for m, d in [(1, 1), (5, 1), (7, 20), (8, 7), (12, 8), (12, 25)]}
        f |= {lunes(pd.Timestamp(y, m, d)) for m, d in [(1, 6), (3, 19), (6, 29), (8, 15), (10, 12), (11, 1), (11, 11)]}
        f |= {e - pd.Timedelta(days=3), e - pd.Timedelta(days=2)}
        f |= {lunes(e + pd.Timedelta(days=o)) for o in (39, 60, 68)}
    return f


def agregar_rezagos(c):
    """Variables que solo usan el pasado del propio hogar (sin fuga de información)."""
    c = c.copy()
    g = c.groupby('id_service').cons
    c['lag24'], c['lag48'], c['lag168'] = g.shift(24), g.shift(48), g.shift(168)
    c['m4w'] = (g.shift(168) + g.shift(336) + g.shift(504) + g.shift(672))/4
    c['r24'] = g.transform(lambda s: s.shift(24).rolling(24).mean())
    c['r168'] = g.transform(lambda s: s.shift(24).rolling(168).mean())
    c['s24'] = g.transform(lambda s: s.shift(24).rolling(24).std())
    c['how'] = c.dow*24 + c.h
    c['fest'] = c.d.isin(festivos_colombia(int(c.d.dt.year.min()), int(c.d.dt.year.max()))).astype(int)
    c['tend'] = c.r24/(c.r168 + 1e-6)
    return c


def wape(y, p):
    return float(np.abs(y - p).sum()/y.sum())


class ModeloDemanda:
    """Gradient boosting sobre calendario, rezagos propios y perfiles del hogar calculados antes del corte."""

    def __init__(self, nombre, cfg):
        self.nombre, self.cfg = nombre, cfg
        self.vars, self.params = SPECS[nombre]

    def _perfiles(self, c, corte):
        tr = c[(c.date < corte) & ~c.anom]
        self.nivel = tr.groupby('id_service').cons.mean().rename('nivel')
        self.hw = tr.groupby(['id_service', 'how']).cons.mean().rename('hw')
        self.hhm = tr.groupby(['id_service', 'h']).cons.mean().rename('hhm')

    def _unir(self, c):
        return c.join(self.nivel, on='id_service').join(self.hw, on=['id_service', 'how']).join(self.hhm, on=['id_service', 'h'])

    def _nuevo(self, **extra):
        m = self.cfg['modelo']
        kw = dict(max_iter=m['max_iter'], learning_rate=m['tasa'], max_leaf_nodes=31, random_state=self.cfg['general']['semilla'])
        kw.update(self.params)
        kw.update(extra)
        return HistGradientBoostingRegressor(**kw)

    def ajustar(self, c, corte, desde=None, cuantiles=False):
        self.corte = pd.Timestamp(corte)
        self._perfiles(c, self.corte)
        d = self._unir(c)
        tr = d[(d.date < self.corte) & ~d.anom].dropna(subset=V_COMPLETO)
        if desde is not None:
            tr = tr[tr.date >= desde]
        self.modelo = self._nuevo().fit(tr[self.vars], tr.cons)
        self.q = {}
        if cuantiles:
            for p in self.cfg['modelo']['cuantiles']:
                self.q[p] = self._nuevo(loss='quantile', quantile=p).fit(tr[self.vars], tr.cons)
        return self

    def predecir(self, c, a, b):
        d = self._unir(c)
        te = d[(d.d >= a) & (d.d <= b) & ~d.anom].dropna(subset=V_COMPLETO).copy()
        te['pred'] = np.clip(self.modelo.predict(te[self.vars]), 0, None)
        for p, mq in self.q.items():
            te[f'q{int(round(p*100))}'] = np.clip(mq.predict(te[self.vars]), 0, None)
        return te


def seleccionar(c, cfg):
    """Validación temporal (origen móvil) solo con datos de entrenamiento. Elige el candidato de menor WAPE;
    si la diferencia es menor a 0,1 punto prefiere el de menos variables."""
    cortes = cfg['modelo']['pliegues']
    filas = []
    for nom in cfg['modelo']['candidatos']:
        w = []
        for a, b in zip(cortes[:-1], cortes[1:]):
            m = ModeloDemanda(nom, cfg).ajustar(c, a)
            te = m.predecir(c, a, (pd.Timestamp(b) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'))
            w.append(wape(te.cons, te.pred))
        filas.append({'candidato': nom, 'WAPE_%': round(float(np.mean(w))*100, 2), **{f'pliegue_{i+1}_%': round(x*100, 2) for i, x in enumerate(w)}})
    t = pd.DataFrame(filas).sort_values('WAPE_%').reset_index(drop=True)
    cand = t[t['WAPE_%'] <= t['WAPE_%'].min() + 0.1].copy()
    cand['n'] = cand.candidato.map(lambda k: len(SPECS[k][0]))
    return t, cand.sort_values(['n', 'WAPE_%']).candidato.iloc[0]
