import ee, requests
import numpy as np
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
INICIO, FIN    = '2015-01-01', '2025-01-01'   # periodo para promediar el clima (FIN es exclusivo)
USAR_CUANTILES = True                          # True = cuartiles | False = usa los umbrales de abajo
UMBRALES_T     = [12, 20, 25]                  # °C (3 cortes -> 4 clases), solo si USAR_CUANTILES = False
UMBRALES_P     = [600, 1300, 2200]             # mm/año (3 cortes -> 4 clases), solo si USAR_CUANTILES = False
RELLENAR_COSTA = True                          # rellena celdas sin dato junto al mar
DIM            = 1600                          # ancho de la imagen en píxeles (si da timeout, baja a 1200)
LEYENDA_POS    = (0.63, 0.015)                 # esquina inferior izquierda de la leyenda (fracción de la figura)
LEYENDA_ANCHO  = 2.3                           # ancho de la leyenda en pulgadas
TITULO = 'South America Climate Map (Earth Engine)\nTemperature vs Precipitation'
# =======================================

# Colores: filas = precipitación (0 = seco ... 3 = húmedo), columnas = temperatura (0 = frío ... 3 = cálido)
COLORES = [
    ['#d9d0ca', '#dcc0a7', '#de9b71', '#e0692a'],   # seco
    ['#b3cfd8', '#a7b5a6', '#9c9478', '#97683a'],
    ['#7ab5cc', '#6e9a95', '#5d7c60', '#4a5b2b'],
    ['#3f9fc7', '#2a7f8c', '#1f5d4f', '#174a22'],   # húmedo
]
PALETA = [c for fila in COLORES for c in fila]       # índice = 4 * precipitación + temperatura

# 1. Países de Sudamérica
paises_sa = ['Colombia', 'Venezuela', 'Guyana', 'Suriname', 'French Guiana', 'Ecuador', 'Peru',
             'Brazil', 'Bolivia', 'Paraguay', 'Chile', 'Argentina', 'Uruguay']
paises = (ee.FeatureCollection('FAO/GAUL/2015/level0')
          .filter(ee.Filter.inList('ADM0_NAME', paises_sa))
          .map(lambda f: f.simplify(1500)))
region = ee.Geometry.Rectangle([-82, -56, -34, 13], 'EPSG:4326', False)
mascara = ee.Image().byte().paint(paises, 1)

# 2. Temperatura media (°C) y precipitación anual media (mm) con ERA5-Land
era = ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR').filterDate(INICIO, FIN)
anios = int(FIN[:4]) - int(INICIO[:4])
if anios <= 0 or era.size().getInfo() == 0:
    raise ValueError('Revisa INICIO y FIN: no hay datos en ese periodo.')
proy = era.first().projection()

temp = (era.select('temperature_2m').mean().subtract(273.15)
        .setDefaultProjection(proy).reproject(proy))
prec = (era.select('total_precipitation_sum').sum().multiply(1000).divide(anios)
        .setDefaultProjection(proy).reproject(proy))

def rellenar(img):
    for _ in range(3):
        img = img.unmask(img.focalMean(1.5, 'circle', 'pixels')).reproject(proy)
    return img

if RELLENAR_COSTA:
    temp, prec = rellenar(temp), rellenar(prec)
temp = temp.resample('bilinear').updateMask(mascara)     # bilineal = bordes de clase suaves
prec = prec.resample('bilinear').updateMask(mascara)

# 3. Umbrales: cuartiles del territorio, o los que fijes tú
ut, up = UMBRALES_T, UMBRALES_P
if USAR_CUANTILES:
    d = (temp.rename('t').addBands(prec.rename('p'))
         .reduceRegion(ee.Reducer.percentile([25, 50, 75]), region.bounds(), 11132,
                       bestEffort=True, maxPixels=1e9, tileScale=4).getInfo())
    def q(banda, p):
        return next((v for k, v in d.items() if k.startswith(banda) and k.endswith(f'p{p}')), None)
    ut_c = [q('t', 25), q('t', 50), q('t', 75)]
    up_c = [q('p', 25), q('p', 50), q('p', 75)]
    if None in ut_c or None in up_c:
        print('No pude calcular los cuartiles (respuesta:', d, '). Uso los umbrales fijos.')
    else:
        ut, up = ut_c, up_c
print('Cortes de temperatura (°C):', [round(x, 1) for x in ut])
print('Cortes de precipitación (mm/año):', [round(x) for x in up])

# 4. Clase bivariada (0 a 15) y colores
tc = temp.gt(ut[0]).add(temp.gt(ut[1])).add(temp.gt(ut[2]))
pc = prec.gt(up[0]).add(prec.gt(up[1])).add(prec.gt(up[2]))
clase = pc.multiply(4).add(tc)
clases_vis = clase.visualize(min=0, max=15, palette=PALETA)
bordes = ee.Image().byte().paint(paises, 0, 1).visualize(palette=['#000000'], opacity=0.9)
imagen = ee.ImageCollection([clases_vis, bordes]).mosaic()

# 5. Descargar la imagen (no se guarda en disco)
url = imagen.getThumbURL({'region': region, 'dimensions': DIM,
                          'crs': 'EPSG:4326', 'format': 'png'})
r = requests.get(url, timeout=900)
if 'image' not in r.headers.get('Content-Type', ''):
    raise RuntimeError('Earth Engine respondió: ' + r.text[:600])
img = Image.open(BytesIO(r.content))

# 6. Figura
ancho, alto = img.size
W = 6.5
mapw = 0.92 * W
maph = mapw * alto / ancho
H = maph / 0.93                              # el mapa ocupa 93 % del alto; el resto es el título
fig = plt.figure(figsize=(W, H), facecolor='white')
ax = fig.add_axes([0.04, 0.0, 0.92, 0.93])
ax.imshow(img)
ax.axis('off')
fig.text(0.5, 0.995, TITULO, ha='center', va='top', fontsize=14)

# 7. Leyenda en forma de rombo: la cuadrícula 4x4 girada 45 grados
lw = LEYENDA_ANCHO
lh = lw * 7.9 / 9.2
leg = fig.add_axes([LEYENDA_POS[0], LEYENDA_POS[1], lw / W, lh / H])
leg.set_xlim(-4.6, 4.6); leg.set_ylim(-1.3, 6.6)
leg.set_aspect('equal'); leg.axis('off')

s2 = np.sqrt(2)
def rot(x, y):                                # gira 45 grados: (temperatura, precipitación) -> pantalla
    return ((x - y) / s2, (x + y) / s2)

for p in range(4):
    for t in range(4):
        pts = [rot(t, p), rot(t + 1, p), rot(t + 1, p + 1), rot(t, p + 1)]
        leg.add_patch(Polygon(pts, closed=True, facecolor=COLORES[p][t],
                              edgecolor='white', linewidth=0.8))

# Esquinas del rombo: abajo = frío y seco | derecha = cálido y seco | izquierda = frío y húmedo | arriba = cálido y húmedo
fs = 8
leg.text(0, -0.2, 'cold\n& dry', ha='center', va='top', fontsize=fs)
leg.text(2.83 + 0.2, 2.83, 'hot\n& dry', ha='left', va='center', fontsize=fs)
leg.text(-2.83 - 0.2, 2.83, 'cold\n& wet', ha='right', va='center', fontsize=fs)
leg.text(0, 5.66 + 0.2, 'hot\n& wet', ha='center', va='bottom', fontsize=fs)
# Ejes: la temperatura crece hacia la derecha, la precipitación hacia la izquierda
leg.text(1.73, 1.10, 'Temperature →', rotation=45, rotation_mode='anchor',
         ha='center', va='center', fontsize=fs)
leg.text(-1.73, 1.10, '← Precipitation', rotation=-45, rotation_mode='anchor',
         ha='center', va='center', fontsize=fs)

plt.show()
