import ee, requests, time
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
ANIO   = 2024      # prueba 2023 o 2022 si el año no está disponible
ESCALA = 3000      # tamaño de celda en metros (múltiplo de 250: 2500, 3000, 4000...)
PPD    = 36        # píxeles por grado (múltiplo de 1; 36 -> imagen final de ~2520 x 2700)
# =======================================

LON0, LON1, LAT0, LAT1 = -18, 52, -35, 40
DX, DY = 7, 5                                  # tamaño de cada trozo en grados
NX, NY = (LON1 - LON0) // DX, (LAT1 - LAT0) // DY
w, h = DX * PPD, DY * PPD

# 1. Países de África (GAUL, por centroide dentro de un polígono que cubre África)
poligono_africa = ee.Geometry.Polygon([[
    [-26, 38], [34, 38], [34, 28], [36, 23], [44, 14],
    [53, 12], [53, -37], [-26, -37]]], 'EPSG:4326', False)

def marcar(f):
    return f.set('en_africa', poligono_africa.contains(f.geometry().centroid(1000), 1000))

africa = (ee.FeatureCollection('FAO/GAUL/2015/level0')
          .map(marcar).filter(ee.Filter.eq('en_africa', True)))
mascara = ee.Image().byte().paint(africa, 1)

# Cajas de cada país (para saltar los trozos de puro océano)
bb = (africa.map(lambda f: ee.Feature(None, {'b': f.geometry().bounds(1000).coordinates().get(0)}))
      .aggregate_array('b').getInfo())
cajas = []
for anillo in bb:
    xs, ys = [p[0] for p in anillo], [p[1] for p in anillo]
    cajas.append((min(xs), min(ys), max(xs), max(ys)))

def hay_tierra(x0, y0, x1, y1):
    return any(not (x1 <= a or x0 >= c or y1 <= b or y0 >= d) for a, b, c, d in cajas)

# 2. Cobertura arbórea (%) de MODIS VCF para el año elegido
col = ee.ImageCollection('MODIS/061/MOD44B')
ultimo = ee.Date(col.aggregate_max('system:time_start')).get('year').getInfo()
sel = col.filterDate(f'{ANIO}-01-01', f'{ANIO + 1}-01-01')
if sel.size().getInfo() == 0:
    raise ValueError(f'No hay datos para {ANIO}. El último año disponible es {ultimo}.')
arboles = sel.first().select('Percent_Tree_Cover')
proj = arboles.projection()

# 3. Quitar agua/sin dato (>100) y agrupar SIN salir de la proyección original
arboles = arboles.updateMask(arboles.lte(100))
grilla = (arboles.reduceResolution(ee.Reducer.mean(), maxPixels=256)
          .reproject(proj.atScale(ESCALA)))
grilla = grilla.updateMask(grilla.gt(1)).updateMask(mascara)   # <1% de árboles = negro

# 4. Paleta viridis
paleta = ['#440154', '#414487', '#2a788e', '#22a884', '#7ad151', '#fde725']
imagen = grilla.visualize(min=0, max=100, palette=paleta)

# 5. Descargar por trozos (con memoria de lo ya descargado)
clave = (ANIO, ESCALA, PPD)
if globals().get('_clave') != clave:
    partes, _clave = {}, clave

def bajar(ij):
    if ij in partes:
        return ij, 'ok'
    i, j = ij
    x0, y0 = LON0 + i * DX, LAT0 + j * DY
    if not hay_tierra(x0, y0, x0 + DX, y0 + DY):
        partes[ij] = None
        return ij, 'vacío'
    reg = ee.Geometry.Rectangle([x0, y0, x0 + DX, y0 + DY], 'EPSG:4326', False)
    err = ''
    for intento in range(3):
        try:
            url = imagen.getThumbURL({'region': reg, 'dimensions': f'{w}x{h}',
                                      'crs': 'EPSG:4326', 'format': 'png'})
            r = requests.get(url, timeout=900)
            if 'image' not in r.headers.get('Content-Type', ''):
                raise RuntimeError(r.text[:300])
            im = Image.open(BytesIO(r.content)).convert('RGBA')
            partes[ij] = im if im.size == (w, h) else im.resize((w, h))
            return ij, 'ok'
        except Exception as e:
            err = str(e)
            time.sleep(5 * (intento + 1))
    return ij, 'fallo: ' + err

tareas = [(i, j) for i in range(NX) for j in range(NY)]
with ThreadPoolExecutor(max_workers=3) as pool:
    resultados = list(pool.map(bajar, tareas))

fallos = [(ij, r) for ij, r in resultados if r.startswith('fallo')]
print(f'Trozos: {len(tareas)} | con tierra: {sum(v is not None for v in partes.values())} | fallidos: {len(fallos)}')
if fallos:
    print('Ejemplo de error:', fallos[0])
    raise RuntimeError('Vuelve a ejecutar esta celda: solo se pedirán los trozos que faltan.')

img = Image.new('RGBA', (NX * w, NY * h), (0, 0, 0, 0))
for (i, j), im in partes.items():
    if im is not None:
        img.paste(im, (i * w, (NY - 1 - j) * h))

# 6. Tipografía manuscrita (si falla, usa serif)
fuente = 'serif'
try:
    rf = requests.get('https://github.com/google/fonts/raw/main/ofl/almendra/Almendra-Regular.ttf', timeout=10)
    rf.raise_for_status()
    with open('Almendra.ttf', 'wb') as f:
        f.write(rf.content)
    fm.fontManager.addfont('Almendra.ttf')
    fuente = fm.FontProperties(fname='Almendra.ttf').get_name()
except Exception:
    pass

# 7. Figura: marco gris oscuro y mapa sobre negro
marco = '#0a0a0a'
fig = plt.figure(figsize=(10, 10.8), facecolor=marco)
ax = fig.add_axes([0.04, 0.035, 0.92, 0.93], facecolor='black')
ax.imshow(img)
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)

fig.text(0.12, 0.40, 'Bosques\nde Africa', color='white', fontsize=56,
         family=fuente, va='top', linespacing=1.0)
fig.text(0.12, 0.245,
         f'Data source - NASA MODIS\nVegetation Continuous Fields\n(MOD44B v061), {ANIO}.\nEarth Engine.',
         color='white', fontsize=14, family=fuente, va='top', linespacing=1.35)

fig.text(0.12, 0.148, 'Porcentaje de cobertura forestal', color='white', fontsize=22,
         family=fuente, va='center')
cax = fig.add_axes([0.10, 0.105, 0.26, 0.014])
cmap = LinearSegmentedColormap.from_list('arboles', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 100), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([0, 25, 50, 75, 100])
cb.set_ticklabels(['0%', '25%', '50%', '75%', '100%'])
cb.ax.tick_params(colors='white', labelsize=13, length=4, pad=6)
for t in cb.ax.get_xticklabels():
    t.set_family(fuente)
cb.outline.set_visible(False)

plt.show()
