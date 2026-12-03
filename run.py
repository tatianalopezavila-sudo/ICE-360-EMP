"""Ejecuta el ICE-360 de punta a punta.   Uso:  python run.py [--config config.toml]"""
import argparse, time
from ice360.config import cargar_config
from ice360 import pipeline, salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.toml')
    a = ap.parse_args()
    cfg = cargar_config(a.config)
    t0 = time.perf_counter()
    R = pipeline.ejecutar(cfg)
    m = salida.escribir(R, cfg)
    C = R['C']
    print(f"\nICE-360 v{cfg['general']['version']} · {len(C)} hogares · modelo: {R['modelo_elegido']}")
    print(f"WAPE horario en El Niño: {R['modelo']['wape_horario']} % · confiabilidad (Spearman-Brown): {R['confiabilidad']['spearman_brown']}")
    print(f"Niveles: {C.nivel.value_counts().to_dict()} · confirmados: {R['ic']['hogares_confirmados']}")
    print(f"Salidas en {cfg['rutas']['salidas']}/ · config sha256 {m['config_sha256'][:12]} · {time.perf_counter() - t0:.0f} s")


if __name__ == '__main__':
    main()
