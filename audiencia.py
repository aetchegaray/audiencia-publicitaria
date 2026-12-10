"""Audiencia potencial de una pantalla publicitaria: lógica de conteo y extrapolación."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd

clases = {0: "persona", 1: "bicicleta", 2: "auto", 3: "moto", 5: "bus", 7: "camion"}
grupo = {"persona": "persona", "auto": "vehiculo", "camion": "vehiculo", "bus": "vehiculo", "moto": "dos_ruedas", "bicicleta": "dos_ruedas"}
categorias = ["peaton", "conductor", "auto", "bus", "camion", "moto", "bicicleta"]


@dataclass
class ParamsConteo:
    """Parámetros que influyen en el conteo. Se guardan junto con los resultados."""
    roi_y_min: float = 0.50          # zona de interés: pie de la caja por debajo de esta fracción de la altura del cuadro (la parte alta de la imagen se ve poco nítida y confunde)
    roi_frac_min: float = 0.1       # fracción mínima de cuadros del track con el pie dentro de la zona
    conf_min_track: float = 0.35     # confianza mediana mínima de la trayectoria/track (descarta detecciones falsas sostenidas). Si el modelo estuvo poco seguro casi todo el recorrido, probablemente no era una persona (postes, sombras).
    dur_min_s: float = 1.0           # duración mínima de la trayectoria unida
    desplaz_min_alturas: float = 1.25 # desplazamiento neto mínimo, en alturas de la propia caja (saca a quien está quieto)
    unir_gap_s: float = 1.5          # hueco máximo entre el fin de un ID y el inicio del siguiente para unirlos.
    unir_dist_alturas: float = 1.5   # distancia máxima entre el punto predicho y el inicio del siguiente track
    conf_min_union: float = 0.35     # confianza mediana mínima de un track para participar en la unión
    unir_vel_min: float = 0.3        # velocidad mínima al final de la trayectoria para unirlo con otro (excluye a quienes estaban prácticamente quietos)
    ocl_gap_s: float = 4.0           # hueco máximo cuando un vehículo tapó al objeto perdido
    ocl_dist_alturas: float = 2.0    # distancia máxima en ese caso (desde donde se perdió o donde habría llegado)
    ocl_frac_min: float = 0.5        # fracción mínima del hueco con un vehículo encima del objeto perdido
    conductor_frac_min: float = 0.40 # fracción mínima de cuadros de una persona sobre una bici o moto para tratarla como conductor (evita duplicados)
    ventana_vel_s: float = 0.5       # ventana para estimar la velocidad al final de un track

    def dict(self):
        return asdict(self)


#Resumen por ID
#Punto de apoyo de cada caja (se toma el pie porque es su posición real en la calle)
def _con_pie(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["px"] = (df.x1 + df.x2) / 2  #Posición horizontal del pie
    df["py"] = df.y2 #Posición vertical del pie
    df["h"] = (df.y2 - df.y1).clip(lower=1) #Altura de la caja
    return df

#Diferenciar peatones de ciclistas
def marcar_conductores(df: pd.DataFrame, p: ParamsConteo) -> pd.Series:
    """Fracción de cuadros en que cada track de persona está montado en una bici o moto.
    Criterio por cuadro: el pie de la persona cae dentro de la caja de la bici/moto, ensanchada un
    20 % a los costados y hasta media altura de persona por debajo.
    """
    df = _con_pie(df)
    per = df[df.clase == "persona"][["clip", "cuadro", "id", "px", "py", "h"]]
    dos = df[df.clase.isin(["bicicleta", "moto"])][["clip", "cuadro", "x1", "y1", "x2", "y2"]]
    if per.empty:
        return pd.Series(dtype=float, name="frac_conductor")
    if dos.empty:
        return pd.Series(0.0, index=per.groupby(["clip", "id"]).size().index, name="frac_conductor")
    m = per.merge(dos, on=["clip", "cuadro"])
    ancho = m.x2 - m.x1
    dentro = ((m.px >= m.x1 - 0.2 * ancho) & (m.px <= m.x2 + 0.2 * ancho)
              & (m.py >= m.y1) & (m.py <= m.y2 + 0.5 * m.h))
    cuadros_montado = m[dentro].groupby(["clip", "id"]).cuadro.nunique()
    total = per.groupby(["clip", "id"]).cuadro.nunique()
    return (cuadros_montado.reindex(total.index).fillna(0) / total).rename("frac_conductor")

#Resumen de la trayectoria de cada ID
def resumir_tracks(df: pd.DataFrame, fps: float, alto_cuadro: int, p: ParamsConteo) -> pd.DataFrame:
    """Una fila por (clip, id) con duración, clase votada, posición inicial/final y velocidad final."""
    df = _con_pie(df).sort_values(["clip", "id", "cuadro"])
    y_roi = p.roi_y_min * alto_cuadro
    df["en_roi"] = df.py >= y_roi
    n_vel = max(2, int(round(p.ventana_vel_s * fps)))

    def por_track(g: pd.DataFrame) -> pd.Series:
        votos = g.groupby("clase").conf.sum()
        ini, fin = g.head(5), g.tail(5)
        ult = g.tail(n_vel)
        dt = (ult.cuadro.iloc[-1] - ult.cuadro.iloc[0]) / fps
        vx = (ult.px.iloc[-1] - ult.px.iloc[0]) / dt if dt > 0 else 0.0
        vy = (ult.py.iloc[-1] - ult.py.iloc[0]) / dt if dt > 0 else 0.0
        return pd.Series({
            "c0": g.cuadro.iloc[0], "c1": g.cuadro.iloc[-1], "n_cuadros": len(g),
            "clase": votos.idxmax(), "frac_clase": votos.max() / votos.sum(),
            "n_clases": g.clase.nunique(), "conf_med": g.conf.median(),
            "x0": ini.px.median(), "y0": ini.py.median(), "xf": fin.px.median(), "yf": fin.py.median(),
            "vx": vx, "vy": vy, "h_med": g.h.median(), "frac_roi": g.en_roi.mean(),
            "cx_fin": (g.x1.iloc[-1] + g.x2.iloc[-1]) / 2, "cy_fin": (g.y1.iloc[-1] + g.y2.iloc[-1]) / 2,
        })

    res = df.groupby(["clip", "id"]).apply(por_track, include_groups=False)
    res["dur_s"] = (res.c1 - res.c0 + 1) / fps
    return res

#Unir fragmentos
#Algún vehículo tapó este lugar?
def _tapado_por_vehiculo(df_clip: pd.DataFrame | None, ra: pd.Series, c_fin: int) -> float:
    """Fracción de los cuadros del hueco en que una caja de vehículo cubre el centro del objeto perdido."""
    if df_clip is None or c_fin - ra.c1 <= 1:
        return 0.0
    v = df_clip[(df_clip.cuadro > ra.c1) & (df_clip.cuadro < c_fin) & df_clip.clase.isin(["auto", "bus", "camion"])]
    cubre = (v.x1 <= ra.cx_fin) & (ra.cx_fin <= v.x2) & (v.y1 <= ra.cy_fin) & (ra.cy_fin <= v.y2)
    return v[cubre].cuadro.nunique() / (c_fin - ra.c1 - 1)

#Unifica IDs que pertenecen a la misma trayectoria
def unir_fragmentos(res: pd.DataFrame, fps: float, p: ParamsConteo,
                    df_tracks: pd.DataFrame | None = None) -> pd.Series:
    """Devuelve, para cada (clip, id), el id de la trayectoria unida a la que pertenece.
    Un track que termina se une con uno que empieza hasta `unir_gap_s` después, del mismo grupo de clase, si el inicio del segundo está cerca de donde el primero habría llegado siguiendo su velocidad final.
    Si un vehículo tapó el lugar donde se perdió el objeto durante la mayor parte del hueco, se acepta un hueco más largo (`ocl_gap_s`) y no se exige que viniera moviéndose (el peatón que espera en el cordón y reaparece cuando pasa el ómnibus).
    """
    raiz = {k: k for k in res.index}

    def buscar(k):
        while raiz[k] != k:
            raiz[k] = raiz[raiz[k]]
            k = raiz[k]
        return k

    gap_max = p.unir_gap_s * fps
    gap_ocl = p.ocl_gap_s * fps
    for clip, r in res.groupby(level="clip"):
        df_clip = None if df_tracks is None else df_tracks[df_tracks["clip"] == clip]
        r = r[r.conf_med >= p.conf_min_union].assign(grupo=lambda x: x.clase.map(grupo))
        candidatos = []
        for a, ra in r.iterrows():
            se_mueve = np.hypot(ra.vx, ra.vy) / ra.h_med >= p.unir_vel_min
            sig = r[(r.grupo == ra.grupo) & (r.c0 > ra.c1) & (r.c0 - ra.c1 <= max(gap_max, gap_ocl))]
            for b, rb in sig.iterrows():
                dt = (rb.c0 - ra.c1) / fps
                h = max(ra.h_med, rb.h_med)
                if se_mueve and rb.c0 - ra.c1 <= gap_max:
                    xp, yp = ra.xf + ra.vx * dt, ra.yf + ra.vy * dt      # dónde debería estar
                    d = np.hypot(rb.x0 - xp, rb.y0 - yp) / h
                    if d <= p.unir_dist_alturas:
                        candidatos.append((d, a, b))
                        continue
                d_quieto = np.hypot(rb.x0 - ra.xf, rb.y0 - ra.yf) / h
                d_pred = np.hypot(rb.x0 - (ra.xf + ra.vx * dt), rb.y0 - (ra.yf + ra.vy * dt)) / h
                d = min(d_quieto, d_pred)
                if d <= p.ocl_dist_alturas and _tapado_por_vehiculo(df_clip, ra, rb.c0) >= p.ocl_frac_min:
                    candidatos.append((d + 0.5, a, b))
        usado_pred, usado_suc = set(), set()
        for d, a, b in sorted(candidatos):
            if a in usado_suc or b in usado_pred:
                continue
            usado_suc.add(a)
            usado_pred.add(b)
            raiz[buscar(b)] = buscar(a)
    return pd.Series({k: buscar(k)[1] for k in res.index}, name="trayectoria").rename_axis(["clip", "id"])


#Pasaje de IDs a trayectorias y resumen
def resumir_trayectorias(res: pd.DataFrame, tray: pd.Series, conductor: pd.Series, fps: float) -> pd.DataFrame:
    """Combina los tracks unidos en trayectorias y calcula el desplazamiento neto."""
    r = res.join(tray).join(conductor).fillna({"frac_conductor": 0.0}).reset_index()
    r = r.sort_values(["clip", "trayectoria", "c0"])

    def por_trayectoria(g: pd.DataFrame) -> pd.Series:
        votos = (g.n_cuadros * g.conf_med).groupby(g.clase).sum()
        w = g.n_cuadros / g.n_cuadros.sum()
        # Desplazamiento: suma de lo que se movió cada fragmento por sí mismo, en alturas de su caja.
        # No incluye el salto entre fragmentos, para que una unión equivocada no fabrique movimiento.
        desplaz_frag = (np.hypot(g.xf - g.x0, g.yf - g.y0) / g.h_med).sum()
        return pd.Series({
            "desplaz_alturas": float(desplaz_frag),
            "ids": list(g.id), "n_fragmentos": len(g),
            "c0": g.c0.min(), "c1": g.c1.max(), "clase": votos.idxmax(),
            "n_clases": g.clase.nunique() + (g.n_clases.max() - 1),
            "conf_med": float((g.conf_med * w).sum()), "h_med": float(np.median(g.h_med)),
            "x0": g.x0.iloc[0], "y0": g.y0.iloc[0], "xf": g.xf.iloc[-1], "yf": g.yf.iloc[-1],
            "frac_roi": float((g.frac_roi * w).sum()),
            "frac_conductor": float((g.frac_conductor * w).sum()),
        })

    t = r.groupby(["clip", "trayectoria"]).apply(por_trayectoria, include_groups=False)
    t["dur_s"] = (t.c1 - t.c0 + 1) / fps
    t["desplaz_px"] = np.hypot(t.xf - t.x0, t.yf - t.y0)
    return t

#Se contabiliza la trayectoria o no según la confianza del cuadro, duración, desplazamiento, etc.
def clasificar_trayectorias(t: pd.DataFrame, p: ParamsConteo) -> pd.DataFrame:
    """Agrega la categoría final y el motivo de descarte de cada trayectoria."""
    t = t.copy()
    motivo = pd.Series("", index=t.index)
    motivo[t.frac_roi < p.roi_frac_min] = "fuera de la zona"
    motivo[(motivo == "") & (t.conf_med < p.conf_min_track)] = "confianza baja"
    motivo[(motivo == "") & (t.dur_s < p.dur_min_s)] = "dura poco"
    motivo[(motivo == "") & (t.desplaz_alturas < p.desplaz_min_alturas)] = "no se desplazó"
    t["motivo_descarte"] = motivo
    t["cuenta"] = motivo == ""
    cat = t.clase.copy()
    es_persona = t.clase == "persona"
    cat[es_persona] = np.where(t.frac_conductor[es_persona] >= p.conductor_frac_min, "conductor", "peaton")
    t["categoria"] = cat
    return t


#Se queda solo con las trayectorias que cuentan y cuenta cuántas hay de cada categoría
def contar(df_tracks: pd.DataFrame, fps: float, alto_cuadro: int, p: ParamsConteo,
           devolver_trayectorias: bool = False):
    """
    Devuelve una tabla clip × categoría con la cantidad que pasó.
    """
    res = resumir_tracks(df_tracks, fps, alto_cuadro, p)
    tray = unir_fragmentos(res, fps, p, df_tracks)
    cond = marcar_conductores(df_tracks, p)
    t = clasificar_trayectorias(resumir_trayectorias(res, tray, cond, fps), p)
    conteo = (t[t.cuenta].groupby(["clip", "categoria"]).size().unstack(fill_value=0)
              .reindex(columns=categorias, fill_value=0))
    conteo = conteo.reindex(sorted(df_tracks["clip"].unique()), fill_value=0)
    return (conteo, t) if devolver_trayectorias else conteo

#Cuenta cuánto saca cado paso - ayuda a explicar el procedimiento
def cascada(df_tracks: pd.DataFrame, fps: float, alto_cuadro: int, p: ParamsConteo) -> pd.DataFrame:
    """Cuánto cambia la cuenta en cada paso: IDs crudos → trayectorias unidas → filtros."""
    _, t = contar(df_tracks, fps, alto_cuadro, p, devolver_trayectorias=True)
    ids = df_tracks.groupby(["clip", "id"]).size().groupby(level="clip").size()
    filas = {"IDs distintos": ids, "trayectorias (tras unir)": t.groupby(level="clip").size()}
    for m in ["fuera de la zona", "confianza baja", "dura poco", "no se desplazó"]:
        filas[f"− {m}"] = t[t.motivo_descarte == m].groupby(level="clip").size()
    filas["cuentan"] = t[t.cuenta].groupby(level="clip").size()
    return pd.DataFrame(filas).fillna(0).astype(int)


@dataclass
class Supuestos:
    """Supuestos de ocupación: cuántas personas van en cada vehículo. Cada uno es una terna (bajo, medio, alto): el central se usa para el perfil y los extremos para la sensibilidad."""
    auto: tuple = (1.1, 1.3, 1.6)
    camion: tuple = (1.0, 1.2, 1.5)
    moto: tuple = (1.0, 1.1, 1.3)
    bicicleta: tuple = (1.0, 1.0, 1.0)
    # Buses: ocupación por franja horaria.
    bus_pico: tuple = (25, 40, 60)
    bus_dia: tuple = (12, 25, 40)
    bus_noche: tuple = (4, 10, 20)
    horas_pico: tuple = (7, 8, 12, 13, 17, 18)

    def dict(self):
        return asdict(self)

#Ocupación del bus según la hora y el nivel elegido (medio por defecto)
def ocupacion_bus(hora: int, s: Supuestos, nivel: int = 1) -> float:
    if hora in s.horas_pico:
        return s.bus_pico[nivel]
    if 7 <= hora < 21:
        return s.bus_dia[nivel]
    return s.bus_noche[nivel]


def audiencia_por_hora(conteo: pd.DataFrame, manifiesto: pd.DataFrame, s: Supuestos,
                       niveles: dict | None = None) -> pd.DataFrame:
    """Audiencia por hora: (peatones + vehículos × ocupación) × factor, donde factor = 3600 / duración exacta del clip. 
   `niveles` permite usar el valor bajo (0) o alto (2) de algún supuesto, ej. {"bus": 0}.
    """
    niveles = niveles or {}
    m = manifiesto.set_index("clip")
    c = conteo.reindex(m.index, fill_value=0)
    factor = 3600 / m.duracion_s
    hora = m.hora.str.slice(0, 2).astype(int)
    out = pd.DataFrame(index=m.index)
    out["hora"] = m.hora
    out["factor"] = factor
    out["peatones"] = c.peaton * factor
    for v in ["auto", "camion", "moto", "bicicleta"]:
        out[f"en {v}"] = c[v] * getattr(s, v)[niveles.get(v, 1)] * factor
    occ_bus = hora.map(lambda h: ocupacion_bus(h, s, niveles.get("bus", 1)))
    out["en bus"] = c.bus * occ_bus * factor
    fuentes = [col for col in out.columns if col == "peatones" or col.startswith("en ")]
    out["total"] = out[fuentes].sum(axis=1)
    return out.reset_index().set_index("hora")


def sensibilidad(conteo: pd.DataFrame, manifiesto: pd.DataFrame, s: Supuestos) -> pd.DataFrame:
    """Total diario al mover un supuesto por vez a su valor bajo y alto."""
    base = audiencia_por_hora(conteo, manifiesto, s).total.sum()
    filas = []
    for k in ["bus", "auto", "camion", "moto"]:
        lo = audiencia_por_hora(conteo, manifiesto, s, {k: 0}).total.sum()
        hi = audiencia_por_hora(conteo, manifiesto, s, {k: 2}).total.sum()
        filas.append({"supuesto": f"ocupación {k}", "bajo": lo, "central": base, "alto": hi,
                      "rango_pct": (hi - lo) / base * 100})
    return pd.DataFrame(filas).sort_values("rango_pct", ascending=False).reset_index(drop=True)

#Ayuda a corregir el muestreo de los buses ya que en algunos clips no hay ningún bus detectado
def suavizar_buses(conteo: pd.DataFrame, manifiesto: pd.DataFrame, ventana: int = 3) -> pd.DataFrame:
    """Reemplaza la cuenta de buses de cada clip por el promedio con las horas vecinas (la hora anterior y la hora posterior). Es el factor más importante de la audiencia y quitarle ese ruido es importante para el cálculo final.
    """
    orden = manifiesto.sort_values("hora")["clip"].tolist()
    c = conteo.reindex(orden).copy()
    b = c["bus"].astype(float).to_numpy()
    k = ventana // 2
    c["bus"] = [np.mean([b[(i + j) % len(b)] for j in range(-k, k + 1)]) for i in range(len(b))]
    return c

#Clasifica según donde apareció cada trayectoria
def origen_trayectorias(t: pd.DataFrame, fps: float = 30, ancho: int = 1280, alto: int = 720,
                        margen: int = 80, y_arriba: int = 470, seg_inicial: float = 0.5) -> pd.Series:
    """Clasifica cada trayectoria según dónde aparece por primera vez, como en el conteo manual.
    - inicial: ya estaba al comienzo del clip;
    - bordes: aparece junto a un borde de la zona
    - adentro: aparece en el medio de la zona. En el conteo manual nadie "aparece adentro", así que el código son sobre todo personas que estaban quietas al inicio.
    """
    def uno(r):
        if r.c0 <= seg_inicial * fps:
            return "inicial"
        if r.y0 >= alto - 40 or r.x0 >= ancho - margen or r.x0 <= margen or r.y0 <= y_arriba:
            return "bordes"
        return "adentro"
    return t.apply(uno, axis=1).rename("origen")
