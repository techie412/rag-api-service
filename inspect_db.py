import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("documents")

print(f"Total chunks stored: {collection.count()}")
print("=" * 60)

results = collection.get(
    limit=3,
    include=["documents", "metadatas", "embeddings"]
)

for i in range(len(results["ids"])):
    print(f"ID       : {results['ids'][i]}")
    print(f"Text     : {results['documents'][i][:120]}...")
    print(f"Metadata : {results['metadatas'][i]}")
    print(f"Vector   : {results['embeddings'][i][:5]}... ({len(results['embeddings'][i])} numbers total)")
    print("-" * 60)
