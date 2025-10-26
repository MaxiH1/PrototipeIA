
from .prompts import plantilla_por_rol
from .retrieve import retrieve_chunks
from .generate import generate_text

def recomendaciones_automatizadas(rol, score, shap_top, perfil):
    trigger = "riesgo" if score >= 0.5 else "mejora"
    intent = f"{trigger} en {', '.join([f for f,_ in shap_top[:2]])}" if shap_top else trigger
    query = f"intervenciones y pautas para {intent}"
    chunks = retrieve_chunks(query, k=5)
    prompt = plantilla_por_rol(rol, perfil, shap_top, chunks, trigger)
    texto, citas = generate_text(prompt, chunks)
    return {"rol": rol, "trigger": trigger, "texto": texto, "citas": citas}
