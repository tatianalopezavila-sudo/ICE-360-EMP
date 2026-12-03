"""Gráficos del proyecto. `todas(R)` devuelve {nombre: figura}; no escribe archivos ni abre ventanas."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .datos import UC
from .indice import NIV

COL = {'Resiliente': '#2e9d57', 'Adaptable': '#cf9b14', 'Vulnerable': '#de7a1d', 'Crítico': '#c63c3c'}


def mapa(R):
    F, C = R['F'], R['C']
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    sc = ax.scatter(F.pico_ratio, F.base_share*100, s=F.kwh_dia*55, c=C.ICE.reindex(F.index), cmap='RdYlGn', edgecolor='k', alpha=.85)
    for h in F.index:
        ax.annotate(h, (F.pico_ratio[h], F.base_share[h]*100), fontsize=7, ha='center', va='center')
    ax.set_xlabel('Peso de la punta (kW en 6–9 p. m. ÷ promedio del día)')
    ax.set_ylabel('Carga permanente (% del consumo)')
    ax.set_title('Mapa de comportamiento (tamaño = kWh/día, color = ICE)')
    plt.colorbar(sc, label='ICE')
    fig.tight_layout()
    return fig


def calor_y_perfiles(R):
    c, C = R['c'], R['C']
    cc = c[~c.anom].assign(ym=lambda x: x.date.dt.strftime('%Y-%m'))
    Hm = cc.groupby(['ym', 'h']).cons.mean().unstack()
    Hm = Hm.div(Hm.mean(axis=1), axis=0)
    hh = c[~c.anom].groupby(['id_service', 'h']).cons.mean().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    im = ax[0].imshow(Hm.values, aspect='auto', cmap='YlOrRd')
    ax[0].set_yticks(range(len(Hm)))
    ax[0].set_yticklabels(Hm.index, fontsize=7)
    ax[0].set_xlabel('hora del día')
    ax[0].set_title('Consumo por hora y mes (1 = promedio del mes)')
    i = list(Hm.index).index('2026-06')
    ax[0].axhline(i - .5, color='b', lw=2)
    ax[0].text(.5, i - .8, 'El Niño →', color='b', fontsize=8)
    plt.colorbar(im, ax=ax[0])
    nv = C.nivel.reindex(hh.index)
    shp = hh.div(hh.sum(1), axis=0)*100
    for n in NIV[::-1]:
        ax[1].plot(range(24), shp[nv == n].mean(), color=COL[n], lw=2, label=f'{n} ({(nv == n).sum()})')
    ax[1].axvspan(18, 21, color='gray', alpha=.15)
    ax[1].set_xlabel('hora del día')
    ax[1].set_ylabel('% del consumo diario por hora')
    ax[1].set_title('Perfil horario por nivel de ICE')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def usos_y_respuesta(R):
    OK, C, raw, simsR = R['OK'], R['C'], R['raw'], R['simsR']
    U = OK.groupby('id_service')[UC].sum()
    U = U.div(U.sum(axis=1), axis=0)*100
    U = U.loc[C.ICE.sort_values(ascending=False).index]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    bot = np.zeros(len(U))
    for k, nm, cl in zip(UC, ['Carga permanente', 'Noche', 'Mañana', 'Día', 'Punta (6–9 p. m.)'], ['#9ab3aa', '#4a6fa5', '#e6b93a', '#17996a', '#c63c3c']):
        ax[0].bar(U.index, U[k], bottom=bot, color=cl, label=nm)
        bot += U[k].values
    ax[0].set_ylim(0, 100)
    ax[0].set_ylabel('% del consumo')
    ax[0].set_title('Usos del hogar (ordenados por ICE; suma = 100 %)')
    ax[0].tick_params(axis='x', labelrotation=90, labelsize=7)
    ax[0].legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.2))
    Rn = (raw.R*100).sort_values()
    lo, hi = (simsR.quantile(.05, axis=1)*100).reindex(Rn.index), (simsR.quantile(.95, axis=1)*100).reindex(Rn.index)
    ax[1].errorbar(range(len(Rn)), Rn, yerr=[Rn - lo, hi - Rn], fmt='o', color='#1888b5', ecolor='#9ab3aa', capsize=3)
    ax[1].axhline(0, color='k', lw=.8)
    ax[1].set_xticks(range(len(Rn)))
    ax[1].set_xticklabels(Rn.index, rotation=90, fontsize=7)
    ax[1].set_ylabel('% por debajo de lo esperado')
    ax[1].set_title('Respuesta a El Niño por hogar (IC 90 %)')
    fig.tight_layout()
    return fig


def modelo_e_impacto(R):
    te, tab, cfg = R['te'], R['imp_tab'], R['cfg']
    sem = te[(te.date >= '2026-09-14') & (te.date < '2026-09-21')].groupby('date')[['cons', 'pred', 'q10', 'q90']].sum()
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].fill_between(sem.index, sem.q10, sem.q90, color='#17996a', alpha=.15, label='Intervalo 80 % (suma de hogares)')
    ax[0].plot(sem.index, sem.cons, color='k', lw=1.4, label='Real')
    ax[0].plot(sem.index, sem.pred, color='#17996a', lw=1.4, label='Modelo')
    ax[0].set_title('Demanda del portafolio, semana del 14 de sept. de 2026')
    ax[0].legend(fontsize=7)
    ax[0].tick_params(axis='x', labelrotation=30, labelsize=7)
    ax[0].set_ylabel('kW (22 hogares)')
    x = np.arange(len(tab))
    n = cfg['impacto']['n_portafolio']
    ax[1].bar(x, tab.MW_punta, yerr=[tab.MW_punta - tab.MW_punta_bajo, tab.MW_punta_alto - tab.MW_punta], color='#1888b5', capsize=4)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(tab['adopción'])
    ax[1].set_title(f'MW menos en la punta ({n:,} hogares)')
    ax[1].set_xlabel('adopción')
    ax[2].bar(x, tab.GWh, yerr=[tab.GWh - tab.GWh_bajo, tab.GWh_alto - tab.GWh], color='#17996a', capsize=4)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels(tab['adopción'])
    ax[2].set_title('GWh ahorrados en el episodio')
    ax[2].set_xlabel('adopción')
    fig.tight_layout()
    return fig


def todas(R):
    return {'1_mapa_comportamiento': mapa(R), '2_calor_y_perfiles': calor_y_perfiles(R),
            '3_usos_y_respuesta': usos_y_respuesta(R), '4_modelo_e_impacto': modelo_e_impacto(R)}
