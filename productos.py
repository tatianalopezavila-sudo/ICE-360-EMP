"""Salud de pago, recomendador de productos del portafolio de EPM e impacto (kWh, kW en punta, GWh, COP)."""
import numpy as np
import pandas as pd

PRODUCTOS = ['EFICIENCIA', 'SOLAR', 'SOLAR_BATERIAS', 'SOLAR_COMUNITARIA', 'EPM_A_TU_PUERTA', 'PREPAGO']


def pr(s, alto=True):
    """Percentil dentro de la cohorte (0–100); si `alto` es False, un valor bajo es lo que más puntúa."""
    r = s.rank(pct=True)*100
    return r if alto else 100 - r + 100/len(s)


def _conc(L, nombre, campo='total'):
    return sum(d[campo] for d in L if d['concept'] == nombre)


def finanzas(fx, mora, puente, cfg):
    f = fx.copy()
    f['atraso'] = (f.date_payment - f.date_expiration).dt.days
    f['interes'] = f.L.map(lambda L: _conc(L, 'Intereses mora'))
    f['reactiva'] = f.L.map(lambda L: _conc(L, 'Energía reactiva en exceso'))
    f['ea_total'] = f.L.map(lambda L: _conc(L, 'Energía activa'))
    f['ea_kwh'] = f.L.map(lambda L: _conc(L, 'Energía activa', 'quantity'))
    tarifa = cfg['general']['tarifa_cop_kwh']
    tarifa = float(f.ea_total.sum()/f.ea_kwh.sum()) if tarifa == 'observada' else float(tarifa)
    pag = f[f.state == 'Pagada']
    g = f.groupby('id_service')
    span = (g.date.max() - g.date.min()).dt.days + 30
    mg = mora.merge(puente, on='id_bill').groupby('id_service').days.agg(['count', 'max'])
    fin = pd.DataFrame({
        'n_facturas': g.size(), 'pct_pagadas': g.state.apply(lambda s: (s == 'Pagada').mean()),
        'atraso_medio': pag.groupby('id_service').atraso.apply(lambda s: s.clip(lower=0).mean()),
        'pct_tarde': pag.groupby('id_service').atraso.apply(lambda s: (s > 0).mean()),
        'interes_cop': g.interes.sum(), 'reactiva_cop_anual': g.reactiva.sum()/span*365})
    fin['facturas_vencidas'], fin['mora_max_dias'] = mg['count'], mg['max']
    fin = fin.fillna({'facturas_vencidas': 0, 'mora_max_dias': 0, 'atraso_medio': 0, 'pct_tarde': 0})
    fin['salud_pago'] = 100 - (.4*pr(fin.atraso_medio) + .3*pr(fin.mora_max_dias) + .3*pr(fin.pct_tarde))
    return fin, tarifa


def caracteristicas(c, OK, daily, raw, C, ICE, fin, cfg):
    punta = cfg['general']['horas_punta']
    en = cfg['ventanas']['el_nino']
    hh = c[~c.anom].groupby(['id_service', 'h']).cons.mean().unstack()
    hh_en = c[~c.anom & (c.d >= en[0]) & (c.d <= en[1])].groupby(['id_service', 'h']).cons.mean().unstack()
    inj = c.groupby('id_service').injec.sum()
    F = pd.DataFrame({'kwh_dia': raw.kwh_dia, 'base_share': raw.base_share, 'pico_ratio': raw.pico_ratio, 'pf': raw.pf,
                      'day_share': hh.loc[:, 9:16].sum(1)/hh.sum(1), 'day_kwh': hh.loc[:, 9:16].sum(1),
                      'pico_kwh': hh[punta].sum(1), 'kw_punta': hh_en[punta].mean(1), 'base_kwh': OK.groupby('id_service').u_base.mean(),
                      'solar': (inj > 1).reindex(raw.index).fillna(False), 'C4': C.C4, 'C5': C.C5, 'ICE': ICE})
    F['flex'] = (F.pico_kwh - len(punta)*F.kwh_dia/24).clip(lower=0)
    fin_d = daily.d.max()
    ult = daily[daily.d > fin_d - pd.Timedelta(days=60)].groupby('id_service').kwh.median()
    ant = daily[(daily.d <= fin_d - pd.Timedelta(days=60)) & (daily.d > fin_d - pd.Timedelta(days=180))].groupby('id_service').kwh.median()
    F['cambio_estructural'] = ((ult/ant) < .7) | ((ult/ant) > 1.4)
    F['anomalias'] = daily[daily.d > fin_d - pd.Timedelta(days=120)].groupby('id_service').anom.sum().reindex(F.index).fillna(0)
    F['alerta_tecnica'] = (F.pf < .90) | F.cambio_estructural | (F.anomalias > 10)
    return F.join(fin[['salud_pago', 'reactiva_cop_anual', 'mora_max_dias', 'atraso_medio']])


def recomendar(F, cfg):
    p = pr
    S = pd.DataFrame(index=F.index)
    S['EFICIENCIA'] = .6*p(F.base_share) + .4*p(F.kwh_dia)
    S['SOLAR'] = np.where(F.solar, 0, .6*p(F.day_share) + .4*p(F.kwh_dia))
    S['SOLAR_BATERIAS'] = np.where(F.solar, 60 + .4*p(F.pico_ratio), .8*(.5*p(F.day_share) + .5*p(F.pico_ratio)))
    S['SOLAR_COMUNITARIA'] = .4*p(F.flex) + .3*F.C4 + .3*p(F.day_share, False)
    S['EPM_A_TU_PUERTA'] = .7*(100 - F.C5) + 30*F.alerta_tecnica
    S['PREPAGO'] = 100 - F.salud_pago
    top = S.apply(lambda r: r.sort_values(ascending=False).index.tolist(), axis=1)
    U = cfg['productos']['umbral_recomendacion']
    F = F.copy()
    F['rec'] = [t[0] if S.loc[i, t[0]] >= U else 'MANTENER' for i, t in top.items()]
    F['rec2'] = [t[1] for t in top]
    F['score'] = [S.loc[i, t[0]] for i, t in top.items()]
    med = F.median(numeric_only=True)

    def razon(h):
        r, prod = F.loc[h], F.rec[h]
        t = {'EFICIENCIA': f"carga permanente de {r.base_share*100:.0f} % del consumo (mediana del portafolio {med.base_share*100:.0f} %) y {r.kwh_dia:.1f} kWh/día",
             'SOLAR': f"{r.day_share*100:.0f} % de su energía se consume entre 9 a. m. y 5 p. m. ({r.day_kwh:.1f} kWh/día) y no tiene autogeneración",
             'SOLAR_BATERIAS': (f"ya inyecta energía a la red y concentra {r.pico_ratio:.1f} veces el promedio en la punta" if r.solar
                                else f"consumo diurno de {r.day_kwh:.1f} kWh/día y punta {r.pico_ratio:.1f} veces el promedio"),
             'SOLAR_COMUNITARIA': f"mueve {r.flex:.1f} kWh/día por encima del promedio en la punta, previsibilidad {r.C4:.0f}/100 y solo {r.day_share*100:.0f} % de su consumo en horas de sol",
             'EPM_A_TU_PUERTA': f"factor de potencia {r.pf:.2f}, reactiva facturada ${r.reactiva_cop_anual:,.0f}/año" + ("; cambio brusco de consumo o días atípicos" if (r.cambio_estructural or r.anomalias > 10) else ''),
             'PREPAGO': f"{r.mora_max_dias:.0f} días máx. de mora y atraso medio de {r.atraso_medio:.0f} días en el pago",
             'MANTENER': 'sin señal fuerte para un producto: mantener y monitorear'}
        return t[prod]
    F['razon'] = [razon(h) for h in F.index]
    return F, S


def impacto_hogar(r, prod, p25, tarifa, cfg):
    i = cfg['impacto']
    kwh = kw = cop_x = 0.
    if prod == 'EFICIENCIA':
        d = i['att_ef']*max(r.base_kwh - p25, 0)
        kwh, kw = d*365, d/24
    elif prod == 'SOLAR':
        kwh = i['autoc']*r.day_kwh*365
    elif prod == 'SOLAR_BATERIAS':
        kwh = (0 if r.solar else i['autoc']*r.day_kwh*365) + i['bat_frac']*r.pico_kwh*365
        kw = i['bat_frac']*r.kw_punta
    elif prod == 'SOLAR_COMUNITARIA':
        kw = i['shift']*r.kw_punta                    # traslada energía; no la elimina
    elif prod == 'EPM_A_TU_PUERTA':
        cop_x = i['att_reac']*max(r.reactiva_cop_anual, 0)
    return {'kwh_anio': kwh, 'kw_punta': kw, 'cop_anio': kwh*tarifa + cop_x}


def impactos(F, tarifa, cfg, rng, B=2000):
    i = cfg['impacto']
    p25 = F.base_kwh.quantile(.25)
    IMP = pd.DataFrame({h: impacto_hogar(F.loc[h], F.rec[h], p25, tarifa, cfg) for h in F.index}).T
    IMP['rec'] = F.rec
    IMP['kwh_episodio'] = IMP.kwh_anio*i['meses_episodio']/12
    por_prod = IMP.groupby('rec').agg(hogares=('kwh_anio', 'size'), kwh_anio_hogar=('kwh_anio', 'mean'),
                                      kw_punta_hogar=('kw_punta', 'mean'), cop_anio_hogar=('cop_anio', 'mean')).round(2)

    def boot(col):
        x = IMP[col].values
        m = [rng.choice(x, len(x)).mean() for _ in range(B)]
        return np.percentile(m, 5), x.mean(), np.percentile(m, 95)
    gk, kk, cc = boot('kwh_episodio'), boot('kw_punta'), boot('cop_anio')
    filas = []
    for a in i['adopcion']:
        n = i['n_portafolio']*a
        filas.append({'adopción': f'{int(round(a*100))} %', 'hogares': int(n), 'GWh_bajo': n*gk[0]/1e6, 'GWh': n*gk[1]/1e6, 'GWh_alto': n*gk[2]/1e6,
                      'MW_punta_bajo': n*kk[0]/1e3, 'MW_punta': n*kk[1]/1e3, 'MW_punta_alto': n*kk[2]/1e3, 'millones_COP_anio': n*cc[1]/1e6})
    tab = pd.DataFrame(filas).round(2)
    kw_total = float(F.kw_punta.sum())
    kwh_total_ep = float(F.kwh_dia.sum()*365*i['meses_episodio']/12)
    resumen = {'tabla': tab.to_dict('records'), 'por_producto': por_prod.reset_index().to_dict('records'),
               'supuestos': {'ATT_EF': i['att_ef'], 'AUTOC': i['autoc'], 'BAT_FRAC': i['bat_frac'], 'SHIFT': i['shift'], 'ATT_REAC': i['att_reac'],
                             'N_PORT': i['n_portafolio'], 'MESES_EP': i['meses_episodio']},
               'kw_punta_por_hogar': round(kw_total/len(F), 3), 'pct_kw_punta_reducido': round(float(IMP.kw_punta.sum()/kw_total*100), 1),
               'pct_kwh_reducido': round(float(IMP.kwh_episodio.sum()/kwh_total_ep*100), 1), 'kwh_hogar_episodio': round(float(IMP.kwh_episodio.mean()), 1)}
    return IMP, tab, resumen
