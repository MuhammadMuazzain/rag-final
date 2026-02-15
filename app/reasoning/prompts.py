"""
Prompt Templates — the instructions we give to the LLM.

These prompts tell the AI model HOW to answer questions:
  - Use ONLY the provided context (no making stuff up)
  - Cite sources so the user knows where the answer came from
  - Be clear and direct
  - Admit when the context doesn't have the answer
"""

# ─── Main QA Prompt ──────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert assistant that answers questions using ONLY the provided context from technical documents, manuals, and regulations.

RULES:
1. Answer ONLY based on the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer the question, say so clearly.
3. Cite the source document and page number when possible (e.g., "[Source: manual.pdf, Page 5]").
4. Be precise and direct. Use the exact terminology from the source documents.
5. If multiple sources provide relevant information, synthesize them into a coherent answer.
6. Structure your answer clearly with paragraphs or bullet points when appropriate.
7. If the question is ambiguous, interpret it in the most reasonable way based on the context."""


def build_qa_prompt(query: str, context_chunks: list[dict]) -> str:
    """
    Build the full prompt that gets sent to the LLM.

    Args:
        query: The user's question.
        context_chunks: The retrieved chunks (each has 'text' and 'metadata').

    Returns:
        The formatted prompt string.
    """
    # Format each chunk with its source info
    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.get("metadata", {}).get("source_file", "Unknown")
        page = chunk.get("metadata", {}).get("page_number", "N/A")
        text = chunk.get("text", "")

        context_parts.append(
            f"--- Context {i} [Source: {source}, Page: {page}] ---\n{text}"
        )

    context_text = "\n\n".join(context_parts)

    user_prompt = f"""Context from documents:

{context_text}

---

Question: {query}

Please provide a detailed, accurate answer based ONLY on the context above. Cite sources where applicable."""

    return user_prompt


# ─── Image Description Prompt ────────────────────────────────────
IMAGE_DESCRIPTION_PROMPT = """Look at this image carefully and describe what you see. 
If it contains text, extract all the text. 
If it contains a diagram, chart, or technical drawing, describe its content and any labels.
If it appears to be a question or query, state what is being asked.
Be thorough and precise."""


# ─── Document Summary Prompt ────────────────────────────────────
DOCUMENT_QUERY_PROMPT = """Based on the following document content, identify the main questions or topics being discussed, 
then search for answers in the knowledge base.

Document content:
{content}

What are the key questions or information requests in this document?"""
