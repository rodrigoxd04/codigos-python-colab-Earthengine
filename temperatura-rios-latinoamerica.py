import ee, requests
from io import BytesIO
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

# ee.Authenticate(); ee.Initialize(project='tu-proyecto-id')

# 1. Latinoamérica
nombres = ['Mexico','Guatemala','Belize','Honduras','El Salvador','Nicaragua',
           'Costa Rica','Panama','Cuba','Haiti','Dominican Republic','Colombia',
           'Venezuela','Guyana','Suriname','French Guiana','Ecuador','Peru',
           'Brazil','Bolivia','Paraguay','Chile','Argentina','Uruguay']
paises = (ee.FeatureCollection("FAO/GAUL/2015/level0")
          .filter(ee.Filter.inList("ADM0_NAME", nombres)))
region = ee.Geometry.Rectangle([-118, -56, -34, 33])

# 2. Temperatura mínima del aire (°C): mínimo de los 12 meses de 2020
temp = (ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
        .filterDate('2020-01-01', '2021-01-01')
        .select('temperature_2m_min')
        .min()
        .subtract(273.15))

# 3. Ríos (asset oficial de HydroSHEDS)
rios = (ee.FeatureCollection('WWF/HydroSHEDS/v1/FreeFlowingRivers')
        .filterBounds(region))

props = rios.first().propertyNames().getInfo()
col_orden = next((c for c in ['RIV_ORD', 'ORD_FLOW', 'ORD_STRA'] if c in props), None)
if col_orden:
    rios = rios.filter(ee.Filter.lte(col_orden, 6))   # menor número = río más grande

mascara = ee.Image().byte().paint(rios, 1, 1)

# 4. Temperatura solo sobre los ríos, con paleta jet
paleta = ['#0000ff', '#00bfff', '#00ffff', '#80ff80', '#ffff00', '#ff8000', '#ff0000']
vmin, vmax = -10, 28
imagen = (temp.updateMask(mascara)
          .visualize(min=vmin, max=vmax, palette=paleta)
          .clip(paises))

# 5. Obtener la imagen para mostrarla (no se guarda en disco)
url = imagen.getThumbURL({'region': region, 'dimensions': 2500, 'format': 'png'})
img = Image.open(BytesIO(requests.get(url).content))

# 6. Figura estilo PythonMaps
fondo = '#000000'
fig = plt.figure(figsize=(12, 12), facecolor=fondo)
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(img)
ax.axis('off')

fig.text(0.1, 0.17, 'Minimum River\nTemperature', color='white',
         fontsize=40, family='serif', style='italic', va='top', linespacing=1.1)
fig.text(0.60, 0.065, 'Data Source - ERA5-Land, HydroSHEDS.', color='white',
         fontsize=11, family='serif')

cax = fig.add_axes([0.1, 0.26, 0.30, 0.012])
cmap = LinearSegmentedColormap.from_list('jet_rio', paleta)
cb = fig.colorbar(ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap),
                  cax=cax, orientation='horizontal')
cb.set_ticks([-10, 0, 10, 20])
cb.ax.tick_params(colors='white', labelsize=11, length=0)
cb.outline.set_visible(False)
cb.set_label('River Temperature °C', color='white', fontsize=13,
             family='serif', labelpad=8)

plt.show()
