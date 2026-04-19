from sentence_transformers import SentenceTransformer


class Embedder:
    # _instance holds the one and only object of this class.
    # _model_name remembers which model was loaded so we can detect mismatches.
    _instance = None
    _model_name = None

    def __new__(cls, model_name: str = "all-MiniLM-L6-v2"):
        if cls._instance is None:
            # First call — create the instance and load the model.
            cls._instance = super().__new__(cls)
            cls._model_name = model_name
            print(f"Loading embedding model: {model_name}")
            # SentenceTransformer(model_name) downloads the model from HuggingFace
            # on first run and caches it at ~/.cache/huggingface/
            # On subsequent runs it loads from that local cache — no internet needed.
            cls._instance.model = SentenceTransformer(model_name)
            print("Embedding model loaded.")

        elif cls._model_name != model_name:
            # Someone tried to use a different model — warn them clearly
            # instead of silently ignoring the new model name.
            raise ValueError(
                f"Embedder already loaded with model '{cls._model_name}'. "
                f"Cannot switch to '{model_name}' at runtime. "
                f"Restart the server to change the model."
            )

        return cls._instance

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        # Takes a list of chunk texts, returns a list of vectors.
        # We process all chunks together (batch) — much faster than one by one.
        # normalize_embeddings=True makes all vectors length 1.
        # This means similarity = dot product, which ChromaDB uses efficiently.
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,   # shows a progress bar for large batches
            batch_size=32,            # process 32 chunks at a time through the model
        )
        # model.encode returns a numpy array — we convert to plain Python list
        # because ChromaDB and JSON don't understand numpy arrays.
        return embeddings.tolist()

    def embed_one(self, text: str) -> list[float]:
        # Convenience method for embedding a single query at search time.
        # Reuses embed_many to keep logic in one place.
        return self.embed_many([text])[0]
