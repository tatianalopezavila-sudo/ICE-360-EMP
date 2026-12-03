"""ICE: métricas por hogar, referencia congelada, pesos por confiabilidad, cortes, intervalos y validación."""
import numpy as np
import pandas as pd
from scipy import stats

CN = ['C1', 'C2', 'C3', 'C4', 'C5']
NIV = ['Crítico', 'Vulnerable', 'Adaptable', 'Resiliente']
# métrica -> ¿un valor más alto es mejor?
MET = {'base_share': False, 'pico_ratio': False, 'R': True, 'wape': False, 'pf': True, 'rex': False, 'vfuera': False}


def _win(df, w):
    return df[(df.d >= w[0]) & (df.d <= w[1])]


def _tm(cfg):
    p = cfg['indice']['recorte_media']
    return lambda s: stats.trim_mean(s.values, p)


def factor_estacional(OK, cfg, rng, B=1000):
    """Cómo cambia el consumo entre el semestre base y jun–sep en un año SIN El Niño (hogares con datos de 2025)."""
    tm = _tm(cfg)
    pre = _win(OK, cfg['ventanas']['base']).groupby('id_service').kwh.apply(tm)
    y = _win(OK, cfg['ventanas']['anio_previo']).groupby('id_service').kwh.agg([tm, 'size'])
    y.columns = ['m', 'n']
    ok = y[y.n >= 60].index.intersection(pre.index)
    s_h = (y.loc[ok, 'm']/pre.loc[ok]).values
    bs = [np.median(rng.choice(s_h, len(s_h))) for _ in range(B)]
    return float(np.median(s_h)), [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], int(len(ok))


def metricas(OK, S, cfg):
    """Magnitudes crudas por hogar a partir de la tabla diaria (OK: días válidos)."""
    tm = _tm(cfg)
    n_punta = len(cfg['general']['horas_punta'])
    g = OK[OK.d >= cfg['ventanas']['base'][0]].groupby('id_service')
    k = g.kwh.sum()
    mp = _win(OK, cfg['ventanas']['base']).groupby('id_service').kwh.apply(tm)
    me = _win(OK, cfg['ventanas']['el_nino']).groupby('id_service').kwh.apply(tm)
    gt = OK.dropna(subset=['aerr']).groupby('id_service')
    return pd.DataFrame({
        'base_share': g.u_base.sum()/k,                       # C1: parte permanente del consumo
        'pico_ratio': (g.pico_kwh.sum()/n_punta)/(k/24),      # C2: kW en punta ÷ kW medios del día
        'R': 1 - me/(mp*S),                                    # C3: reducción en El Niño frente a lo esperado
        'wape': gt.aerr.sum()/gt.kwh_t.sum(),                  # C4: error horario del modelo (menos = más previsible)
        'pf': k/np.sqrt(k**2 + g.react.sum()**2),              # C5: factor de potencia
        'rex': g.rex.sum()/k, 'vfuera': g.vfuera.sum()/(g.size()*24), 'kwh_dia': k/g.size()})


class Referencia:
    """Distribución de referencia congelada: permite puntuar hogares nuevos sin reprocesar el portafolio."""

    def __init__(self, raw=None, valores=None):
        self.v = valores if valores is not None else {m: np.sort(raw[m].dropna().values) for m in MET}

    def pct(self, m, x):
        r = self.v[m]
        x = np.asarray(x, dtype=float)
        menor, menor_igual = np.searchsorted(r, x, 'left'), np.searchsorted(r, x, 'right')
        p = 100*(menor + .5*(menor_igual - menor))/len(r)
        return p if MET[m] else 100 - p

    def a_dict(self):
        return {m: [round(float(x), 6) for x in v] for m, v in self.v.items()}

    @classmethod
    def desde_dict(cls, d):
        return cls(valores={m: np.sort(np.array(v)) for m, v in d.items()})


def puntuar(raw, ref):
    C = pd.DataFrame(index=raw.index)
    C['C1'] = ref.pct('base_share', raw.base_share.values)
    C['C2'] = ref.pct('pico_ratio', raw.pico_ratio.values)
    C['C3'] = ref.pct('R', raw.R.values)
    C['C4'] = ref.pct('wape', raw.wape.values)
    C['C5'] = (ref.pct('pf', raw.pf.values) + ref.pct('rex', raw.rex.values) + ref.pct('vfuera', raw.vfuera.values))/3
    return C


def asignar_nivel(ice, cortes):
    return pd.Series(np.array(NIV)[np.digitize(ice, cortes)], index=ice.index)


def calibrar(OK, cfg, rng):
    """Calibra una sola vez: factor estacional, referencia, pesos (experto × confiabilidad) y cortes de nivel."""
    S, S_ic, S_n = factor_estacional(OK, cfg, rng)
    raw = metricas(OK, S, cfg)
    ref = Referencia(raw)
    C = puntuar(raw, ref)
    A, B = puntuar(metricas(OK[OK.wk % 2 == 0], S, cfg), ref), puntuar(metricas(OK[OK.wk % 2 == 1], S, cfg), ref)
    rel = np.array([stats.spearmanr(A[k], B[k].reindex(A.index))[0] for k in CN])
    prior = np.array(cfg['indice']['pesos_experto'], dtype=float)
    W = prior*np.clip(rel, .05, 1)
    W = W/W.sum()
    ICE = (C[CN]*W).sum(axis=1)
    cortes = [float(x) for x in ICE.quantile(cfg['indice']['cortes_percentiles'])]
    return {'S': S, 'S_ic90': S_ic, 'S_n': S_n, 'ref': ref, 'W': W, 'rel': rel, 'prior': prior, 'cortes': cortes}, raw, C


def ice_de(C, calib):
    ICE = (C[CN]*calib['W']).sum(axis=1)
    return ICE, asignar_nivel(ICE, calib['cortes'])


def remuestrear(OK, pos, rng):
    """Bootstrap por bloques de semanas completas dentro de cada hogar."""
    sel = []
    for h, ws in pos.items():
        k = list(ws)
        sel += [ws[w] for w in rng.choice(k, len(k))]
    return OK.iloc[np.concatenate(sel)]


def bootstrap(OK, calib, cfg, rng):
    OKr = OK.reset_index(drop=True)
    pos = {h: {w: ix.values for w, ix in gg.groupby('wk').groups.items()} for h, gg in OKr.groupby('id_service')}
    ice, R = [], []
    for _ in range(cfg['indice']['n_bootstrap']):
        raw = metricas(remuestrear(OKr, pos, rng), calib['S'], cfg)
        ice.append(ice_de(puntuar(raw, calib['ref']), calib)[0])
        R.append(raw.R)
    return pd.concat(ice, axis=1), pd.concat(R, axis=1)


def estabilidad(sims, nivel_base, calib):
    niv = sims.apply(lambda col: asignar_nivel(col.fillna(col.mean()), calib['cortes']))
    return niv.eq(nivel_base, axis=0).mean(axis=1)


def confiabilidad_ice(OK, calib, cfg):
    ref = calib['ref']
    a = ice_de(puntuar(metricas(OK[OK.wk % 2 == 0], calib['S'], cfg), ref), calib)[0]
    b = ice_de(puntuar(metricas(OK[OK.wk % 2 == 1], calib['S'], cfg), ref), calib)[0]
    r = float(stats.spearmanr(a, b.reindex(a.index))[0])
    return {'spearman_mitades': round(r, 2), 'spearman_brown': round(2*r/(1 + r), 2),
            'por_componente': {k: round(float(v), 2) for k, v in zip(CN, calib['rel'])}}


def sensibilidad(C, calib):
    """Cambia cada peso ±20 % y mide cuántos hogares cambian de nivel (cortes recalculados) y la concordancia de ranking."""
    W, Cm = calib['W'], C[CN].values
    base_n = np.digitize(Cm @ W, np.quantile(Cm @ W, [.2, .5, .8]))
    ch, tau = {}, {}
    for i, nm in enumerate(CN):
        c_, t_ = [], []
        for f in (.8, 1.2):
            w = W.copy(); w[i] *= f; w /= w.sum()
            s = Cm @ w
            c_.append(np.mean(np.digitize(s, np.quantile(s, [.2, .5, .8])) != base_n)*100)
            t_.append(stats.kendalltau(s, Cm @ W)[0])
        ch[nm], tau[nm] = round(float(max(c_)), 1), round(float(min(t_)), 2)
    return ch, tau


def observado(OK, raw, cfg, rng):
    """Lo que realmente se ve en El Niño: consumo vs. 2025, respuesta C3 y cambio en el peso de la punta."""
    tm = _tm(cfg)
    en = _win(OK, cfg['ventanas']['el_nino']).groupby('id_service').kwh.agg([tm, 'size'])
    y25 = _win(OK, cfg['ventanas']['anio_previo']).groupby('id_service').kwh.agg([tm, 'size'])
    en.columns, y25.columns = ['m', 'n'], ['m', 'n']
    ok = y25[y25.n >= 60].index.intersection(en.index)
    lg = np.log(en.loc[ok, 'm']/y25.loc[ok, 'm']).values
    bs = [rng.choice(lg, len(lg)).mean() for _ in range(2000)]
    sh = lambda w: _win(OK, w).groupby('id_service').apply(lambda x: x.pico_kwh.sum()/x.kwh.sum())
    dp = (sh(cfg['ventanas']['el_nino']) - sh(cfg['ventanas']['base'])).dropna()*100
    return {'yoy_media_geom_pct': round(float((np.exp(lg.mean()) - 1)*100), 1),
            'yoy_mediana_pct': round(float((np.exp(np.median(lg)) - 1)*100), 1),
            'ic90_pct': [round(float((np.exp(np.percentile(bs, 5)) - 1)*100), 1), round(float((np.exp(np.percentile(bs, 95)) - 1)*100), 1)], 'n': int(len(ok)),
            'R_mediana_pct': round(float(raw.R.median()*100), 1),
            'R_ic90': [round(float(np.percentile(raw.R, 5)*100), 1), round(float(np.percentile(raw.R, 95)*100), 1)],
            'delta_punta_pp': round(float(dp.median()), 2), 'delta_punta_p_wilcoxon': round(float(stats.wilcoxon(dp)[1]), 3)}
