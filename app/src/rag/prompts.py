
def plantilla_por_rol(rol, perfil, shap_top, chunks, trigger):
    drivers = ", ".join([f for f,_ in shap_top[:2]]) if shap_top else "factores clave"
    citas = "\n".join([f"- {c['doc']} p.{c.get('page','?')}" for c in chunks])
    return f"""Eres un copiloto clínico-educativo. Adapta el tono a {rol}.
Evento: {trigger}. Drivers: {drivers}.
Perfil: {perfil}.
Incluye 3-5 acciones concretas y breve justificación con citas:
{citas}
No realices diagnósticos; sugiere consulta profesional si hay señales de alarma.
"""
