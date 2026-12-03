"""Lectura de la configuración y utilidades de reproducibilidad."""
import hashlib, json, os, tomllib


def cargar_config(ruta="config.toml"):
    with open(ruta, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_ruta"] = os.path.abspath(ruta)
    return cfg


def hash_config(cfg):
    limpio = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(limpio, sort_keys=True).encode()).hexdigest()


def sha256_archivo(ruta, bloque=1 << 20):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def rng(cfg, desplazamiento=0):
    """Generador aleatorio independiente por tarea: el orden de ejecución no cambia los resultados."""
    import numpy as np
    return np.random.default_rng(cfg["general"]["semilla"] + desplazamiento)
