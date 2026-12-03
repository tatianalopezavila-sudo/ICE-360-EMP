"""Orquestación de punta a punta. `ejecutar(cfg)` devuelve todos los resultados; `puntuar_nuevos` puntúa hogares nuevos."""
import copy
import numpy as np
import pandas as pd
from . import datos, modelo as mdl, indice as ix, productos as pr, reentrenamiento as rt
from .config import rng


def _agg_error(te):
    te = te.assign(aerr=(te.cons - te.pred).abs())
    return te.groupby(['id_service', 'd']).agg(aerr=('aerr', 'sum'), kwh_t=('cons', 'sum')).reset_index()


def ejecutar(cfg, log=print):
    R = {'cfg': cfg}
    log('1/8 Carga y auditoría de datos')
    raw = datos.cargar(cfg)
    fx = datos.preparar_facturas(raw['fact'])
    c, daily = datos.tabla_horaria(raw['cons'], cfg)
    D = datos.usos_diarios(c, daily, cfg)
    R['auditoria'], R['conciliacion'], R['anomalias'] = datos.auditar(raw, fx, c, daily, cfg)
    R['usos_cierre_max_error'] = float((D[datos.UC].sum(axis=1) - D.kwh).abs().max())
    R['usos_negativos'] = int((D[datos.UC] < -1e-9).sum().sum())

    log('2/8 Selección del modelo (validación temporal)')
    c = mdl.agregar_rezagos(c)
    R['seleccion'], elegido = mdl.seleccionar(c, cfg)
    R['modelo_elegido'] = elegido

    log('3/8 Modelo final y evaluación en El Niño')
    ent, en = cfg['ventanas']['entrenamiento_hasta'], cfg['ventanas']['el_nino']
    m = mdl.ModeloDemanda(elegido, cfg).ajustar(c, ent, cuantiles=True)
    te = m.predecir(c, *en)
    refs = {'Referencia: igual hora, semana anterior': te.lag168, 'Referencia: promedio 4 semanas, misma hora': te.m4w,
            'Referencia: perfil hora-semana del hogar': te.hw, 'Referencia: igual hora, ayer': te.lag24}
    tabla = {f'Modelo ({elegido})': te.pred, **refs}
    R['tabla_modelo'] = pd.DataFrame({k: {'WAPE horario %': mdl.wape(te.cons, v)*100, 'MAE kWh/h': float(np.abs(te.cons - v).mean())} for k, v in tabla.items()}).T.round(3)
    ag = te.groupby('date').agg(y=('cons', 'sum'), p=('pred', 'sum'))
    pk = ag.groupby(ag.index.normalize()).agg(y=('y', 'max'), p=('p', 'max'))
    dia = te.groupby(['id_service', 'd'])
    R['modelo'] = {'elegido': elegido, 'wape_horario': round(mdl.wape(te.cons, te.pred)*100, 2),
                   'wape_ref_mejor': round(float(R['tabla_modelo'].iloc[1:, 0].min()), 2),
                   'wape_diario': round(mdl.wape(dia.cons.sum(), dia.pred.sum())*100, 2),
                   'mape_punta_portafolio': round(float((np.abs(pk.y - pk.p)/pk.y).mean()*100), 2), 'n_test': int(len(te)),
                   'cobertura_intervalo_80': round(float(((te.cons >= te.q10) & (te.cons <= te.q90)).mean()*100), 1)}
    m0 = mdl.ModeloDemanda(elegido, cfg).ajustar(c, cfg['modelo']['pliegues'][0])
    neu = m0.predecir(c, cfg['modelo']['pliegues'][0], cfg['modelo']['pliegues'][-1])
    neu = neu[neu.d < pd.Timestamp(cfg['modelo']['pliegues'][-1])]
    nin = m0.predecir(c, *en)
    R['deriva'] = {'wape_neutro': round(mdl.wape(neu.cons, neu.pred)*100, 2), 'wape_nino': round(mdl.wape(nin.cons, nin.pred)*100, 2)}
    R['te'], R['modelo_obj'] = te, m

    log('4/8 Índice: calibración, intervalos y validación')
    OK = D[~D.anom].merge(_agg_error(te), on=['id_service', 'd'], how='left')
    R['OK'], R['c'], R['D'], R['daily'] = OK, c, D, daily
    calib, rawm, C = ix.calibrar(OK, cfg, rng(cfg, 1))
    ICE, niv = ix.ice_de(C, calib)
    sims, simsR = ix.bootstrap(OK, calib, cfg, rng(cfg, 2))
    C = C.assign(ICE=ICE, nivel=niv, ice_lo=sims.quantile(.05, axis=1).reindex(C.index), ice_hi=sims.quantile(.95, axis=1).reindex(C.index))
    C['estabilidad'] = ix.estabilidad(sims, niv, calib)
    C['nivel_estado'] = np.where(C.estabilidad >= cfg['indice']['estabilidad_minima'], 'confirmado', 'en transición')
    R.update(calib=calib, raw=rawm, C=C, sims=sims, simsR=simsR)
    R['ic'] = {'ancho_medio': round(float((C.ice_hi - C.ice_lo).mean()), 1), 'hogares_confirmados': int((C.nivel_estado == 'confirmado').sum())}
    R['confiabilidad'] = ix.confiabilidad_ice(OK, calib, cfg)
    R['sensibilidad'], R['kendall_min'] = ix.sensibilidad(C, calib)
    R['observado'] = ix.observado(OK, rawm, cfg, rng(cfg, 3))

    log('5/8 Salud de pago, recomendador e impacto')
    fin, tarifa = pr.finanzas(fx, raw['mora'], raw['puente'], cfg)
    F = pr.caracteristicas(c, OK, daily, rawm, C, ICE, fin, cfg)
    F, S = pr.recomendar(F, cfg)
    IMP, imp_tab, imp_res = pr.impactos(F, tarifa, cfg, rng(cfg, 4))
    rho = ix.stats.spearmanr(C.ICE, fin.salud_pago.reindex(C.index))
    R.update(fin=fin, tarifa=tarifa, F=F, S=S, IMP=IMP, imp_tab=imp_tab, impacto=imp_res,
             icevspago={'rho': round(float(rho[0]), 2), 'p': round(float(rho[1]), 2)}, port=raw['port'])

    log('6/8 Simulación de reentrenamiento')
    R['reentrenamiento'], R['modelo_vigente'] = rt.simular(c, cfg, elegido, m, R['deriva']['wape_neutro']/100)
    log('7/8 Listo')
    return R


def puntuar_nuevos(cons_nuevos, cfg, R):
    """Puntúa hogares nuevos contra la referencia congelada, sin reprocesar el portafolio.
    Los perfiles propios del hogar se calculan con sus lecturas anteriores a la fecha de entrenamiento."""
    c, daily = datos.tabla_horaria(cons_nuevos, cfg)
    D = datos.usos_diarios(c, daily, cfg)
    c = mdl.agregar_rezagos(c)
    m = copy.copy(R['modelo_obj'])
    m._perfiles(c, m.corte)
    te = m.predecir(c, *cfg['ventanas']['el_nino'])
    OK = D[~D.anom].merge(_agg_error(te), on=['id_service', 'd'], how='left')
    raw = ix.metricas(OK, R['calib']['S'], cfg)
    C = ix.puntuar(raw, R['calib']['ref'])
    ICE, niv = ix.ice_de(C, R['calib'])
    return C.assign(ICE=ICE, nivel=niv)
