import ee, requests
import numpy as np
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
PAIS    = 'Peru'                       # nombre en inglés (GAUL)
TITULO  = 'Perú - Cobertura Forestal'
ANIO    = 2019                         # Copernicus tiene datos de 2015 a 2019
RELIEVE = True                         # sombreado suave de montañas (SRTM)
DIM     = 2400                         # ancho de la imagen en píxeles (si da timeout, baja a 1800)
# =======================================

PALETA = ['#440154', '#482878', '#3e4989', '#31688e', '#26828e',
          '#1f9e89', '#35b779', '#6ece58', '#b5de2b', '#fde725']      # viridis

# 1. País (geometrías simplificadas para que sea liviano)
paises = (ee.FeatureCollection('FAO/GAUL/2015/level0')
          .filter(ee.Filter.eq('ADM0_NAME', PAIS))
          .map(lambda f: f.simplify(500)))
if paises.size().getInfo() == 0:
    raise ValueError(f"No encontré '{PAIS}'. Usa el nombre en inglés.")
region = paises.geometry().bounds(100)
mascara = ee.Image().byte().paint(paises, 1)

# 2. Cobertura arbórea (%)
col = (ee.ImageCollection('COPERNICUS/Landcover/100m/Proba-V-C3/Global')
       .filterDate(f'{ANIO}-01-01', f'{ANIO + 1}-01-01'))
if col.size().getInfo() == 0:
    raise ValueError(f'No hay datos para {ANIO}. Usa un año entre 2015 y 2019.')
arboles = col.first().select('tree-coverfraction')
arboles = (arboles.updateMask(arboles.lte(100))        # quita valores sin dato
                  .updateMask(arboles.gt(0))           # 0 % de árboles = negro
                  .updateMask(mascara))                # solo dentro del país
imagen = arboles.visualize(min=0, max=100, palette=PALETA)

if RELIEVE:
    srtm = ee.Image('USGS/SRTMGL1_003').select('elevation')
    sombra = ee.Terrain.hillshade(srtm.multiply(2)).divide(255).multiply(0.35).add(0.65)
    imagen = imagen.multiply(sombra).toByte()

# 3. Descargar la imagen (no se guarda en disco)
url = imagen.getThumbURL({'region': region, 'dimensions': DIM,
                          'crs': 'EPSG:4326', 'format': 'png'})
r = requests.get(url, timeout=900)
if 'image' not in r.headers.get('Content-Type', ''):
    raise RuntimeError('Earth Engine respondió: ' + r.text[:600])
img = Image.open(BytesIO(r.content))

# 4. Figura: fondo negro, título arriba, leyenda a la derecha del mapa
fondo = '#050505'
ancho, alto = img.size
W = 8.0
H = 0.88 * W * (alto / ancho) / 0.91          # el mapa ocupa 88 % del ancho y 91 % del alto

fig = plt.figure(figsize=(W, H), facecolor=fondo)
ax = fig.add_axes([0.02, 0.03, 0.88, 0.91])
ax.imshow(img)
ax.axis('off')

fig.text(0.46, 0.975, TITULO, color='white', fontsize=26, fontweight='bold',
         ha='center', va='center')

cax = fig.add_axes([0.68, 0.565, 0.29, 0.017])
cmap = LinearSegmentedColormap.from_list('viridis_gee', PALETA)
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 100), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([0, 25, 50, 75, 100])
cb.ax.tick_params(colors='white', labelsize=11, length=3, pad=4)
cb.outline.set_visible(False)
cb.set_label('cobertura forestal (%)', color='white', fontsize=13, labelpad=6)

fig.text(0.025, 0.012,
         f'Forest Cover {ANIO} • Copernicus / Earth Engine' + (' • SRTM DEM' if RELIEVE else ''),
         color='#cccccc', fontsize=10, ha='left', va='center')

plt.show()
