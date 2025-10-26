
# Placeholder de generación: llamaría a Hugging Face Inference API
def generate_text(prompt, chunks):
    texto = "• Acción 1...\n• Acción 2...\n• Acción 3..."
    citas = [{"doc":c["doc"], "page":c.get("page")} for c in chunks[:3]]
    return texto, citas
