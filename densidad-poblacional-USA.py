import ee, requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# ============ CONFIGURACIÓN ============
ESCALA = 2000      # tamaño de celda en metros
DIM    = 3000      # ancho de la imagen en píxeles
VMIN, VMAX = 0.5, 4
# =======================================

# Estados Unidos continental (sin Alaska ni Hawái)
pais = (ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017')
        .filter(ee.Filter.eq('country_na', 'United States')))
if pais.size().getInfo() == 0:
    raise ValueError("No encontré 'United States' en LSIB.")
region = ee.Geometry.Rectangle([-125, 24, -66.5, 50])

dens = (ee.ImageCollection('CIESIN/GPWv411/GPW_Population_Density')
        .sort('system:time_start', False).first()
        .select('population_density'))

grilla = (dens.reduceResolution(ee.Reducer.max(), maxPixels=1024)
          .reproject('EPSG:4326', None, ESCALA))

paleta = ['#3b0000', '#8a0000', '#d92000', '#ff6a00', '#ffb000', '#ffff40']
imagen = (grilla.add(1).log10()
          .updateMask(grilla.gt(1))
          .clip(pais)
          .visualize(min=VMIN, max=VMAX, palette=paleta))

url = imagen.getThumbURL({'region': region, 'dimensions': DIM, 'format': 'png'})
r = requests.get(url, timeout=600)
if 'image' not in r.headers.get('Content-Type', ''):
    raise RuntimeError('Earth Engine respondió: ' + r.text[:600])
img = Image.open(BytesIO(r.content))

# Figura: mapa arriba y franja negra abajo con título y leyenda
ancho, alto = img.size
fondo = '#080808'
W = 14
H = (W * 0.96) * (alto / ancho) / 0.76
fig = plt.figure(figsize=(W, H), facecolor=fondo)
ax = fig.add_axes([0.02, 0.20, 0.96, 0.76])
ax.imshow(img)
ax.axis('off')

fig.text(0.03, 0.12, 'densidad poblacional', color='white',
         fontsize=32, family='serif', va='center')
fig.text(0.03, 0.04, 'Estados Unidos • 2020 • Data Source - GPW v4.11 (CIESIN) / Earth Engine',
         color='#cccccc', fontsize=11, family='serif')

cax = fig.add_axes([0.62, 0.09, 0.32, 0.022])
cmap = LinearSegmentedColormap.from_list('dens', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(VMIN, VMAX), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([1, 2, 3, 4])
cb.set_ticklabels(['10', '100', '1,000', '10,000'])
cb.ax.tick_params(colors='white', labelsize=12, length=0, pad=8)
cb.outline.set_visible(False)
cb.ax.set_title('Habitantes por km²', color='white', fontsize=15,
                family='serif', pad=12)

plt.show()
