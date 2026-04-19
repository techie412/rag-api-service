import anthropic


class LLMService:
    def __init__(self):
        # Anthropic client automatically reads ANTHROPIC_API_KEY from .env
        self.client = anthropic.Anthropic()
        self.model = "claude-opus-4-7"

        # System prompt tells Claude exactly what role to play.
        # We keep it strict — answer ONLY from context, don't make things up.
        self.system_prompt = (
            "You are a helpful assistant that answers questions strictly based "
            "on the document context provided to you. "
            "Always structure your answer clearly. "
            "If the context does not contain enough information to answer "
            "the question, say: 'The document does not cover this topic.' "
            "Never make up information that is not in the context."
        )

    def get_answer(self, query: str, chunks: list[dict]) -> str:
        # chunks come from vector_store.search()
        # each chunk is a dict with "text", "doc_name", "chunk_index" etc.

        # Build a readable context block from the retrieved chunks
        context = self._build_context(chunks)

        # Build the full user message — context first, then the question
        user_message = (
            f"Here are the relevant sections from the document:\n\n"
            f"{context}\n\n"
            f"Using only the context above, answer this question:\n"
            f"{query}"
        )

        # Call Claude with streaming enabled internally.
        # get_final_message() waits for the full response before returning.
        # We use adaptive thinking so Claude reasons carefully when needed.
        with self.client.messages.stream(
            model=self.model,
            max_tokens=1024,
            thinking={"type": "adaptive"},
            system=self.system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ],
        ) as stream:
            message = stream.get_final_message()

        # message.content is a list of blocks — text blocks and thinking blocks.
        # We only want the text block (the actual answer).
        answer = next(
            (block.text for block in message.content if block.type == "text"),
            "No answer generated."
        )

        return answer

    def _build_context(self, chunks: list[dict]) -> str:
        # Format each chunk clearly so Claude knows where each piece comes from.
        # We include doc_name and chunk_index so Claude can reference them.
        parts = []
        for i, chunk in enumerate(chunks):
            part = (
                f"[Section {i + 1} — {chunk['doc_name']} "
                f"(chunk {chunk['chunk_index']})]:\n"
                f"{chunk['text']}"
            )
            parts.append(part)

        # Join all sections with a clear separator
        return "\n\n---\n\n".join(parts)
