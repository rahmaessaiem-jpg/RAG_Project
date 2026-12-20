from groq import Groq
import config

def build_augmented_prompt(query: str, retrieved_chunks: list) -> str:
    context_str = ""
    for idx, chunk in enumerate(retrieved_chunks, 1):
        context_str += f"\n[Passage {idx} - Source: {chunk['source']}, Page: {chunk['page']}]\n{chunk['content']}\n"

    prompt = f"""You are a scientific documentation assistant. Answer the user's question using ONLY the provided context passages below.
If the provided context does not contain enough information to answer the question, state strictly: "L'information demandée n'est pas présente dans le corpus."

CONTEXT:
{context_str}

QUESTION:
{query}

INSTRUCTIONS:
- Ground your response strictly in the provided passages.
- Cite the exact source document and page number for your claims.
"""
    return prompt

def generate_rag_answer(query: str, retrieved_chunks: list):
    if not retrieved_chunks:
        return "L'information demandée n'est pas présente dans le corpus.", []

    prompt = build_augmented_prompt(query, retrieved_chunks)
    client = Groq(api_key=config.GROQ_API_KEY)
    
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model=config.LLM_MODEL,
        temperature=0.0
    )
    
    answer_text = response.choices[0].message.content
    sources = [f"{c['source']} (Page {c['page']})" for c in retrieved_chunks]
    return answer_text, list(set(sources))