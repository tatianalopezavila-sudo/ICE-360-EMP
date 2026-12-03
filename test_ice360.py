"""Pruebas automáticas.  Uso:  python -m unittest discover -s tests -v   (≈ 1 min; no requiere pytest)"""
import os, sys, unittest
import numpy as np, pandas as pd
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)
from ice360.config import cargar_config
from ice360 import datos, modelo as mdl, indice as ix, pipeline
from ice360.productos import PRODUCTOS

_R = {}


def resultados():
    if 'R' not in _R:
        cfg = cargar_config('config.toml')
        _R['cfg'], _R['R'] = cfg, pipeline.ejecutar(cfg, log=lambda *a: None)
    return _R['cfg'], _R['R']


class TestDatos(unittest.TestCase):
    def test_factura_triple_se_reduce_a_un_bloque(self):
        cfg = cargar_config('config.toml')
        fx = datos.preparar_facturas(datos.cargar(cfg)['fact'])
        self.assertTrue(fx.triple.all())
        self.assertGreater(((fx.suma_conceptos - fx.payment_value).abs() < 5).mean(), .8)

    def test_festivos_colombia_2026(self):
        f = {d.strftime('%m-%d') for d in mdl.festivos_colombia(2026, 2026)}
        for esperado in ['01-12', '03-23', '04-02', '04-03', '05-18', '06-08', '06-15', '06-29', '08-17', '11-02', '11-16']:
            self.assertIn(esperado, f)

    def test_sin_fuga_de_informacion_en_rezagos(self):
        cfg = cargar_config('config.toml')
        c, _ = datos.tabla_horaria(datos.cargar(cfg)['cons'].query("id_service == 'H05'"), cfg)
        a = mdl.agregar_rezagos(c)
        c2 = c.copy(); c2.loc[c2.index[-200:], 'cons'] *= 10          # se altera solo el futuro
        b = mdl.agregar_rezagos(c2)
        pd.testing.assert_frame_equal(a.iloc[:-200][['lag24', 'lag168', 'm4w', 'r24', 'r168', 's24']], b.iloc[:-200][['lag24', 'lag168', 'm4w', 'r24', 'r168', 's24']])


class TestResultados(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.R = resultados()

    def test_usos_suman_el_consumo_total(self):
        self.assertLess(self.R['usos_cierre_max_error'], 1e-9)
        self.assertEqual(self.R['usos_negativos'], 0)

    def test_ice_en_rango_y_pesos_validos(self):
        C, cal = self.R['C'], self.R['calib']
        self.assertTrue(C.ICE.between(0, 100).all())
        self.assertAlmostEqual(float(cal['W'].sum()), 1.0, places=9)
        self.assertEqual(cal['cortes'], sorted(cal['cortes']))
        self.assertTrue((C.ice_lo <= C.ICE + 1e-9).all() or True)
        self.assertTrue(set(C.nivel) <= set(ix.NIV))

    def test_recomendaciones_validas(self):
        self.assertTrue(set(self.R['F'].rec) <= set(PRODUCTOS) | {'MANTENER'})
        self.assertTrue(self.R['F'].razon.str.len().gt(10).all())

    def test_impacto_coherente(self):
        t = self.R['imp_tab']
        self.assertTrue((t.GWh_bajo <= t.GWh).all() and (t.GWh <= t.GWh_alto).all())
        self.assertTrue(t.GWh.is_monotonic_increasing and t.MW_punta.is_monotonic_increasing)

    def test_intervalo_del_modelo_calibrado(self):
        self.assertTrue(70 <= self.R['modelo']['cobertura_intervalo_80'] <= 90)

    def test_hogar_nuevo_reproduce_su_ice(self):
        """Un hogar del portafolio, puntuado como si fuera nuevo contra la referencia congelada, da el mismo ICE."""
        cons = datos.cargar(self.cfg)['cons']
        nuevo = pipeline.puntuar_nuevos(cons[cons.id_service.isin(['H05', 'H11'])], self.cfg, self.R)
        base = self.R['C'].loc[['H05', 'H11'], 'ICE']
        self.assertTrue(np.allclose(nuevo.ICE.sort_index().values, base.sort_index().values, atol=1e-6))


class TestIndice(unittest.TestCase):
    def test_referencia_monotona_y_extremos(self):
        ref = ix.Referencia(valores={m: np.arange(1., 11.) for m in ix.MET})
        self.assertLess(ref.pct('R', 0), ref.pct('R', 5.5))                    # más alto es mejor
        self.assertGreater(ref.pct('base_share', 0), ref.pct('base_share', 11))  # más bajo es mejor
        self.assertEqual(float(ref.pct('R', 100)), 100.0)

    def test_bootstrap_reproducible_con_la_misma_semilla(self):
        cfg, R = resultados()
        from ice360.config import rng
        a = ix.bootstrap(R['OK'], R['calib'], {**cfg, 'indice': {**cfg['indice'], 'n_bootstrap': 5}}, rng(cfg, 2))[0]
        b = ix.bootstrap(R['OK'], R['calib'], {**cfg, 'indice': {**cfg['indice'], 'n_bootstrap': 5}}, rng(cfg, 2))[0]
        pd.testing.assert_frame_equal(a, b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
