"""Run: python examples/demo.py"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splotdb import SplotDB, hash_embed


DOCUMENTS = [
    (
        "paper-1",
        "Badania ultrasonograficzne monitorują pęcherzyki jajnikowe w procedurach IVF.",
        {"type": "paper", "year": 2026, "topic": "IVF"},
    ),
    (
        "paper-2",
        "Modele językowe wspierają wyszukiwanie artykułów biomedycznych za pomocą RAG.",
        {"type": "paper", "year": 2025, "topic": "AI"},
    ),
    (
        "note-1",
        "Przegląd literatury: pęcherzyki jajnikowe i ocena ultrasonograficzna.",
        {"type": "note", "year": 2026, "topic": "IVF"},
    ),
]


def main() -> None:
    db_path = Path(__file__).with_name("demo_splot.db")
    with SplotDB(db_path) as db:
        db.create_collection("research", dimensions=128)
        for document_id, content, metadata in DOCUMENTS:
            db.upsert("research", document_id, content, hash_embed(content), metadata)
        db.connect("research", "note-1", "paper-1", "cites", {"confidence": 0.95})
        db.build_hnsw("research", m=4, ef_construction=16)

        print("Database:", db_path)
        print("Stats:", db.stats("research"))
        print("\nVector search for: 'pęcherzyki jajnikowe'")
        results = db.search("research", hash_embed("pęcherzyki jajnikowe"), limit=3)
        for result in results:
            print(f"  score={result['score']:.3f} | {result['id']} | {result['text']}")
        print("\nHNSW approximate search:")
        print(db.search_approx("research", hash_embed("pęcherzyki jajnikowe"), limit=2))
        print("\nHybrid vector + BM25 + graph:")
        for item in db.search_hybrid("research", hash_embed("pęcherzyki jajnikowe"), "pęcherzyki jajnikowe", limit=3):
            print(f"  fusion={item['fusion_score']:.5f} | {item['id']} | signals={item['signals']}")
        print("\nReferences for note-1:", db.neighbors("research", "note-1"))
        print("\nThis demo uses LEXICAL hash embeddings, not semantic AI embeddings.")


if __name__ == "__main__":
    main()
