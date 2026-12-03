"""Simulación del ciclo de reentrenamiento: evento climático, deriva de datos (PSI) y deriva de error."""
import numpy as np
import pandas as pd
from .modelo import ModeloDemanda, wape


def psi(ref, nuevo, bins=8):
    q = np.quantile(ref, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    a = np.histogram(ref, q)[0]/len(ref) + 1e-3
    b = np.histogram(nuevo, q)[0]/len(nuevo) + 1e-3
    return float(np.sum((b - a)*np.log(b/a)))


def sesgo(y, p):
    return float((p.sum() - y.sum())/y.sum()*100)


def decidir(psi_v, w, w0, evento, cfg):
    r = []
    if evento:
        r.append('evento_climatico')
    if psi_v > cfg['reentrenamiento']['psi_umbral']:
        r.append('deriva_datos')
    if w > cfg['reentrenamiento']['error_factor']*w0:
        r.append('deriva_error')
    return r


def simular(c, cfg, nombre, vigente, w0):
    """Cada ventana se evalúa con el modelo vigente; si salta un disparador se entrena un retador con datos
    anteriores a la ventana y solo se promueve si mejora el error sin aumentar el sesgo."""
    ref = (c[(c.date < vigente.corte) & ~c.anom].pipe(lambda d: d.cons/d.id_service.map(vigente.nivel))).values
    reg = []
    for i, (a, b) in enumerate(cfg['reentrenamiento']['ventanas']):
        t = vigente.predecir(c, a, b)
        w, s = wape(t.cons, t.pred), sesgo(t.cons, t.pred)
        p = psi(ref, (t.cons/t.id_service.map(vigente.nivel)).values)
        raz = decidir(p, w, w0, i == 0, cfg)
        acc, wc = 'sin cambios', np.nan
        if raz:
            ch = ModeloDemanda(nombre, cfg).ajustar(c, a, desde=pd.Timestamp(a) - pd.Timedelta(days=cfg['reentrenamiento']['dias_entrenamiento']))
            t2 = ch.predecir(c, a, b)
            wc, sc = wape(t2.cons, t2.pred), sesgo(t2.cons, t2.pred)
            if wc < w*(1 - cfg['reentrenamiento']['mejora_minima']) and abs(sc) <= abs(s) + .5:
                vigente, acc = ch, 'PROMOVIDO'
            else:
                acc = 'retador rechazado'
        reg.append({'ventana': f'{a} a {b}', 'WAPE_%': round(w*100, 2), 'sesgo_%': round(s, 2), 'PSI': round(p, 3),
                    'disparadores': ','.join(raz) or '-', 'WAPE_retador_%': None if np.isnan(wc) else round(wc*100, 2), 'accion': acc})
    return pd.DataFrame(reg), vigente
