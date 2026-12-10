# Audiencia potencial de una pantalla publicitaria

Estimación de cuántas personas pasan, hora por hora, frente a una pantalla publicitaria en 18 de Julio y Ejido (Montevideo). Se usaron 24 clips de un minuto, uno por hora, del viernes 23/10/2026: personas, autos y buses se detectan y siguen con YOLO + ByteTrack, se cuentan los que pasarony se extrapola a personas por hora con supuestos de ocupación de los vehículos.

## Resultados principales

| | |
|---|---|
| Audiencia potencial del día | **~236.000 personas** (entre 174.000 y 313.000 según la ocupación que se suponga para los buses) |
| Composición | 57 % en bus · 20 % a pie · 19 % en auto · 4 % moto, bici y camión |
| Franja más fuerte | Mediodía (12–15 h): ~19.400 personas por hora |
| Error del conteo de peatones contra el conteo manual | 4 % medio por clip de día (6 clips revisados), +56 % a las 03:30 |
| Solución de referencia (manifiesto) contra el conteo manual | Cuenta 1,6 a 1,9 veces más peatones |

## Estructura

```
audiencia.py                     lógica de conteo, extrapolación, suavizado y sensibilidad
notebooks/
  Seguimiento.ipynb              detección + seguimiento de los 24 clips (Colab con GPU)
  Conteo.ipynb                   reproduce todas las cifras y figuras a partir de datos/tracks (sin GPU)
datos/
  manifiesto.csv                 los 24 clips: hora, duración, SHA-256 y conteos de referencia
  tracks/tracks_HHMMSS.csv       salida del seguimiento: una fila por caja y cuadro (.csv o .csv.gz)
  tracks/parametros_seguimiento.json
  conteo_manual.csv              conteos manuales de peatones (6 clips)
  extra/                         seguimiento del clip 13:30 con el ByteTrack original (comparación)
resultados/                      tablas y figuras generadas por Conteo.ipynb
```

## Cómo reproducir las cifras

Seguimiento (opcional, ya hecho): notebooks/Seguimiento.ipynb en Colab con GPU. Se suben los 24 clips de sample, que se verifican por SHA-256, y genera las tablas de datos/tracks/. La corrida guardada generó tablas idénticas a las incluidas.
Conteo: notebooks/Conteo.ipynb lee datos/ y audiencia.py y genera todo resultados/. En una computadora: pip install -r requirements.txt y abrir el notebook con Jupyter. En Colab: subir la carpeta a Google Drive, la primera celda monta Drive y se ubica en notebooks/ (ajustar la ruta).

Los dos notebooks están guardados con sus salidas, así que se pueden revisar las cifras sin ejecutarlos.

## Clips usados

Los 24 clips de la carpeta `sample`, de `2st01_20261023_003000.mp4` a `2st01_20261023_233000.mp4`, todos verificados por SHA-256 contra `datos/manifiesto.csv`. No se procesó la grabación completa (`full`).

## Parámetros que influyen en el conteo

| Etapa | Parámetro | Valor | Dónde |
|---|---|---|---|
| Detección | modelo · tamaño de imagen · confianza mínima | `yolo26s.pt` · 1280 · 0,1 | `datos/tracks/parametros_seguimiento.json` |
| Seguimiento | tracker · memoria | ByteTrack · `track_buffer` 150 (~5 s) | ídem |
| Zona | límite · fracción mínima dentro | mitad inferior (y ≥ 360 px) · 10 % del recorrido | `ParamsConteo` en `audiencia.py` |
| Filtros | confianza mediana · duración · **desplazamiento** | 0,35 · 1 s · **1,25 alturas de la caja** | ídem |
| Unión de fragmentos | hueco · distancia · tras oclusión | 1,5 s · 1,5 alturas · 4 s si lo tapó un vehículo | ídem |
| Ocupación | auto · bus (pico / día / noche) | 1,3 · 40 / 25 / 10 (con rango bajo–alto) | `Supuestos` en `audiencia.py` |

El conjunto completo queda registrado en `resultados/parametros_usados.json` cada vez que se ejecuta `Conteo.ipynb`. El significado de cada parámetro está comentado en `audiencia.py`. El que más mueve el conteo de peatones es el desplazamiento mínimo, calibrado con el conteo manual. El supuesto que más mueve la audiencia total es la ocupación de los buses (±30 %, ver la sensibilidad en `Conteo.ipynb`).
