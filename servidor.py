"""Servidor del ICE-360: API JSON + app web. Solo biblioteca estándar de Python.
Uso:  python servidor.py [puerto]   ->  http://localhost:8000
Los datos salen de datos/ice_real.json, que genera ICE_notebook_real.ipynb.
"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

AQUI = os.path.dirname(os.path.abspath(__file__))
K_MIN = 5                                   # no se publican grupos con menos de 5 hogares
with open(os.path.join(AQUI, 'datos', 'ice_real.json'), encoding='utf-8') as f:
    J = json.load(f)
H = {h['t']: h for h in J['hogares']}

def agregado(por):
    campos = {'nivel': 'nivel', 'producto': 'rec'}
    if por not in campos:
        return None
    g = {}
    for h in J['hogares']:
        g.setdefault(h[campos[por]], []).append(h)
    return [{'grupo': k, 'n': len(v), 'ice_prom': round(sum(x['ice'] for x in v) / len(v), 1)}
            for k, v in sorted(g.items()) if len(v) >= K_MIN]

class Handler(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        cuerpo = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(cuerpo))); self.end_headers(); self.wfile.write(cuerpo)

    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == '/api/ice':
            return self._json(J)
        if u.path == '/api/hogares':
            return self._json(J['hogares'])
        if u.path.startswith('/api/hogares/'):
            h = H.get(u.path.rsplit('/', 1)[1])
            return self._json(h) if h else self._json({'error': 'Hogar no encontrado'}, 404)
        if u.path == '/api/agregado':
            r = agregado(q.get('por', ['nivel'])[0])
            return self._json(r) if r is not None else self._json({'error': 'Use por=nivel o por=producto'}, 400)
        if u.path == '/api/impacto':
            return self._json(J['impacto'])
        if u.path == '/api/validacion':
            return self._json({'validacion': J['validacion'], 'auditoria': J['auditoria'], 'reentrenamiento': J['reentrenamiento'], 'pesos': J['pesos'], 'cortes': J['cortes']})
        if u.path in ('/', '/index.html'):
            with open(os.path.join(AQUI, 'index.html'), 'rb') as f:
                cuerpo = f.read()
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(cuerpo))); self.end_headers(); return self.wfile.write(cuerpo)
        self._json({'error': 'Ruta no encontrada'}, 404)

    def log_message(self, *a): pass

if __name__ == '__main__':
    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f'ICE-360 en http://localhost:{puerto}  ({len(H)} hogares)')
    ThreadingHTTPServer(('0.0.0.0', puerto), Handler).serve_forever()
