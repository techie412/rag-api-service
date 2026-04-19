import re
from typing import Any


class RecursiveChunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Try splitting by these separators in order — biggest logical unit first
        self.separators = ["\n\n", "\n", ". ", " "]

    # ─── PUBLIC METHOD ────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> list[dict[str, Any]]:
        text = self._clean_text(text)
        raw_chunks = self._split(text, self.separators)
        return self._attach_metadata(raw_chunks)

    # ─── CORE RECURSIVE SPLIT ─────────────────────────────────────────────────

    def _split(self, text: str, separators: list[str]) -> list[str]:
        # Base case: if the text already fits in one chunk, return it as-is
        if len(text) <= self.chunk_size:
            return [text]

        separator = separators[0]          # pick the current best separator
        remaining = separators[1:]         # fallback separators for recursion

        parts = text.split(separator)      # split text on the chosen separator

        chunks = []
        current = ""                       # we build chunks by merging parts

        for part in parts:
            candidate = current + separator + part if current else part

            if len(candidate) <= self.chunk_size:
                # This part still fits — keep merging
                current = candidate
            else:
                # Adding this part would exceed chunk_size
                if current:
                    chunks.append(current.strip())  # save what we have so far

                # Now decide what to do with this part alone
                if len(part) > self.chunk_size:
                    # This single part is already too big
                    # → recurse with the next (finer) separator
                    if remaining:
                        sub_chunks = self._split(part, remaining)
                        chunks.extend(sub_chunks)
                    else:
                        # No more separators left — hard cut at chunk_size
                        chunks.extend(self._hard_cut(part))
                    current = ""
                else:
                    # Part fits on its own — start a new current with it
                    current = part

        # Don't forget the last accumulated chunk
        if current:
            chunks.append(current.strip())

        # Remove any empty strings that snuck in
        chunks = [c for c in chunks if c]

        # Apply overlap — stitch the end of each chunk onto the start of next
        return self._apply_overlap(chunks)

    # ─── OVERLAP ──────────────────────────────────────────────────────────────

    def _apply_overlap(self, chunks: list[str]) -> list[str]:
        if len(chunks) <= 1:
            return chunks

        overlapped = [chunks[0]]

        for i in range(1, len(chunks)):
            prev = chunks[i - 1]
            curr = chunks[i]

            # Take the last `overlap` characters from the previous chunk
            overlap_text = prev[-self.chunk_overlap:]

            # Prepend them to the current chunk
            merged = overlap_text + " " + curr

            # If the merged version is still within size, use it
            if len(merged) <= self.chunk_size:
                overlapped.append(merged.strip())
            else:
                overlapped.append(curr)   # overlap would make it too big — skip

        return overlapped

    # ─── HARD CUT (last resort) ───────────────────────────────────────────────

    def _hard_cut(self, text: str) -> list[str]:
        # When no separator works, brute-force cut at chunk_size boundaries
        return [
            text[i: i + self.chunk_size]
            for i in range(0, len(text), self.chunk_size)
        ]

    # ─── METADATA ─────────────────────────────────────────────────────────────

    def _attach_metadata(self, chunks: list[str]) -> list[dict[str, Any]]:
        # Wrap each chunk string into a dict with useful metadata
        return [
            {
                "text": chunk,
                "chunk_index": i,
                "char_count": len(chunk),
            }
            for i, chunk in enumerate(chunks)
        ]

    # ─── TEXT CLEANING ────────────────────────────────────────────────────────

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\r\n", "\n", text)    # normalize Windows line endings
        text = re.sub(r"\r", "\n", text)       # normalize old Mac line endings
        text = re.sub(r"\n{3,}", "\n\n", text) # collapse 3+ newlines into 2
        text = re.sub(r" {2,}", " ", text)     # collapse multiple spaces into 1
        return text.strip()
