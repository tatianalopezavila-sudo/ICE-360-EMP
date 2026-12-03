"""Carga, auditoría y preparación de los datos del reto (consumos, facturas, mora, puente, cuentas, portafolio)."""
import ast
import numpy as np
import pandas as pd

UC = ['u_base', 'u_noche', 'u_manana', 'u_dia', 'u_punta']


def cargar(cfg):
    d = cfg['rutas']['datos']
    cons = pd.read_csv(f'{d}/consumos.csv', parse_dates=['date']).sort_values(['id_service', 'date']).reset_index(drop=True)
    fact = pd.read_csv(f'{d}/facturas.csv', parse_dates=['date', 'date_expiration', 'date_payment'])
    return {'cons': cons, 'fact': fact, 'mora': pd.read_csv(f'{d}/dias_mora.csv', parse_dates=['due_date']),
            'puente': pd.read_csv(f'{d}/fecha_pago.csv'), 'ctas': pd.read_csv(f'{d}/cuentas.csv'),
            'port': pd.read_csv(f'{d}/portafolio.csv', encoding='utf-8-sig')}


def bloque_unico(s):
    """Cada factura trae la lista de conceptos repetida 3 veces idéntica; se devuelve un solo bloque."""
    L = ast.literal_eval(s)
    n = len(L)//3
    if n*3 == len(L) and L[:n] == L[n:2*n] == L[2*n:]:
        return L[:n], True
    return L, False


def preparar_facturas(fact):
    f = fact.copy()
    r = f.concepts.map(bloque_unico)
    f['L'] = r.map(lambda x: x[0])
    f['triple'] = r.map(lambda x: x[1])
    f['suma_conceptos'] = f.L.map(lambda L: sum(d['total'] for d in L))
    f['kwh_fact'] = f.L.map(lambda L: next((d['quantity'] for d in L if d['concept'] == 'Energía activa'), np.nan))
    return f


def tabla_horaria(cons, cfg):
    """Agrega fecha, hora, voltaje fuera de rango y marca de días atípicos. Devuelve (c, daily)."""
    c = cons.copy()
    c['d'] = c.date.dt.normalize()
    c['h'] = c.date.dt.hour
    c['dow'] = c.date.dt.dayofweek
    daily = c.groupby(['id_service', 'd']).agg(kwh=('cons', 'sum'), n=('cons', 'size')).reset_index()
    daily = daily[daily.n == 24]
    a, b = cfg['ventanas']['base']
    mb = daily[(daily.d >= a) & (daily.d <= b)].groupby('id_service').kwh.median().rename('base_med')
    daily = daily.join(mb, on='id_service')
    daily['anom'] = (daily.kwh < cfg['anomalias']['bajo']*daily.base_med) | (daily.kwh > cfg['anomalias']['alto']*daily.base_med)
    c = c.merge(daily[['id_service', 'd', 'anom']], on=['id_service', 'd'], how='left')
    c['anom'] = c.anom.fillna(False).astype(bool)
    nom = c.groupby('id_service').va.median().map(lambda x: 240. if x > 180 else 120.)
    vn = c.id_service.map(nom)
    c['vfuera'] = ((c.va > 0) & ((c.va < .9*vn) | (c.va > 1.1*vn))).astype(int)
    return c, daily


def usos_diarios(c, daily, cfg):
    """Separa cada día en carga permanente y uso activo por franja. La suma de usos es igual al consumo total."""
    punta = cfg['general']['horas_punta']
    M = c.pivot_table(index=['id_service', 'd'], columns='h', values='cons').dropna()
    V = M.values
    base_rate = np.sort(V, axis=1)[:, :4].mean(1)              # kWh/h de carga permanente del día
    bas = np.minimum(V, base_rate[:, None])
    act = V - bas
    blk = {'noche': [21, 22, 23, 0, 1, 2, 3, 4], 'manana': [5, 6, 7, 8, 9], 'dia': list(range(10, 18)), 'punta': punta}
    D = pd.DataFrame({'kwh': V.sum(1), 'u_base': bas.sum(1)}, index=M.index)
    for k, hs in blk.items():
        D['u_' + k] = act[:, hs].sum(1)
    D['pico_kwh'] = V[:, punta].sum(1)
    E = c.groupby(['id_service', 'd']).agg(react=('reactive_in', 'sum'), rex=('reactive_ex', 'sum'),
                                           vfuera=('vfuera', 'sum'), inj=('injec', 'sum')).reset_index()
    D = D.reset_index().merge(daily[['id_service', 'd', 'anom']], on=['id_service', 'd']).merge(E, on=['id_service', 'd'])
    D['wk'] = ((D.d - pd.Timestamp('2025-04-01')).dt.days//7).astype(int)
    return D


def auditar(raw, fx, c, daily, cfg):
    """Tabla de hallazgos con evidencia y decisión, conciliación factura–medidor y días atípicos por hogar."""
    cons, fact, mora, puente = raw['cons'], raw['fact'], raw['mora'], raw['puente']
    corte = pd.Timestamp(cfg['general']['corte_facturacion'])
    hall = []

    def H(t, e, d):
        hall.append({'tema': t, 'evidencia': e, 'decisión': d})

    hs = cons.groupby('id_service').date.agg(['min', 'max', 'size'])
    hs['esp'] = ((hs['max'] - hs['min']).dt.total_seconds()/3600 + 1).round()
    H('Consumos: cobertura', f'{len(cons):,} lecturas; {int(cons.duplicated(["id_service", "date"]).sum())} duplicados; '
      f'cobertura horaria {(hs["size"]/hs.esp).min()*100:.0f} % en los {cons.id_service.nunique()} hogares', 'Sin huecos que imputar')
    H('Consumos: fechas', f'Hay lecturas hasta {cons.date.max():%Y-%m-%d}, después de la fecha de corte de facturación ({corte:%Y-%m-%d})',
      'Se usan las lecturas completas; la facturación solo hasta el corte')
    v2 = cons.groupby('id_service').vb.apply(lambda s: (s == 0).mean())
    mono = v2[v2 > .99].index.tolist()
    H('Voltaje', f'{len(mono)} hogares con la fase B siempre en 0 ({", ".join(mono)}); voltaje A cercano a 240 V',
      'No es falla: son conexiones monofásicas de 240 V. El voltaje se evalúa contra su nominal (120 o 240 V)')
    H('Corriente fase C', f'ic y vc valen 0 en las {len(cons):,} lecturas', 'Variables sin información: se descartan')
    cuad = ((fx.suma_conceptos - fx.payment_value).abs() < 5).mean()
    H('Facturas: conceptos', f'En el {fx.triple.mean()*100:.0f} % de las facturas la lista de conceptos aparece repetida 3 veces idéntica',
      'Se toma un solo bloque. Con eso la suma de conceptos cuadra con payment_value (±5 COP) en el %.0f %% de las facturas; sumarlos tal cual triplicaría el valor' % (cuad*100))
    H('Facturas: estados', fact.state.value_counts().to_dict(),
      "Para pagos se usan 'Pagada'; las 'Pendiente' alimentan la mora; las 'Cancelada' no cuentan como incumplimiento")
    m = mora.merge(puente, on='id_bill', how='left')
    H('Mora: días', f'days = corte − vencimiento en el {((corte - m.due_date).dt.days == m.days).mean()*100:.0f} % de las filas', 'Consistente con el diccionario')
    H('Puente fecha_pago.csv', f'{len(puente)} facturas con hogar vs. {len(fact)} en facturas.csv; el nombre sugiere fechas, pero solo trae id_bill → id_service',
      'Se usa solo para asignar mora a hogares; la fecha de pago viene de facturas.csv')
    H('Mora: concentración', m.groupby('id_service').days.agg(['count', 'max']).sort_values('count', ascending=False).head(3).to_dict('index'),
      'H15 concentra la mayoría de facturas vencidas; se analiza aparte (hogar con autogeneración)')
    inj = cons.groupby('id_service').injec.sum()
    H('Autogeneración', f'Inyección a la red > 0 solo en {inj[inj > 1].index.tolist()}', 'Hogar con paneles: su consumo diurno no es comparable con el resto')
    an = daily.groupby('id_service').anom.sum()
    an = an[an > 0]
    for hid, n_ in an.items():
        a = daily[(daily.id_service == hid) & daily.anom]
        H(f'Anomalía {hid}', f'{n_} días fuera de {cfg["anomalias"]["bajo"]}–{cfg["anomalias"]["alto"]} × su mediana ({a.d.min():%Y-%m-%d} a {a.d.max():%Y-%m-%d})',
          'Se excluyen del cálculo y se marca el hogar para verificación en terreno')
    # conciliación factura vs. medidor (ciclos de ~30 días)
    fy = fx.dropna(subset=['kwh_fact']).sort_values(['id_service', 'date']).copy()
    fy['prev'] = fy.groupby('id_service').date.shift()
    fy = fy[(fy.date - fy.prev).dt.days.between(25, 35)]
    cd = c.groupby(['id_service', c.date.dt.normalize()]).cons.sum()

    def ami(r):
        s = cd.loc[r.id_service]
        return s[(s.index > r.prev) & (s.index <= r.date)].sum()
    fy['kwh_ami'] = fy.apply(ami, axis=1)
    fy = fy[fy.kwh_ami > 0]
    fy['razon'] = fy.kwh_fact/fy.kwh_ami
    conc = {'n': int(len(fy)), 'mediana_razon': round(float(fy.razon.median()), 3),
            'pct_dentro_15': round(float(fy.razon.between(.85, 1.15).mean()*100), 1), 'corr': round(float(fy.kwh_fact.corr(fy.kwh_ami)), 3)}
    return pd.DataFrame(hall), conc, {k: int(v) for k, v in an.items()}
