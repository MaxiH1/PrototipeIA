
# Placeholder de retrieve: consulta Qdrant y devuelve top-k chunks
def retrieve_chunks(query, k=5):
    # TODO: implementar qdrant-client + embeddings search
    return [{"doc":"NICE CG170", "page": "12", "text":"Ejemplo de pauta...", "score":0.87}] * k
