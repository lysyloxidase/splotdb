"""Synthetic, public-data-style biomedical retrieval demo (no real citations)."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from splotdb import SplotDB, biomedical_metadata, hash_embed


with TemporaryDirectory() as directory:
    with SplotDB(Path(directory) / "research.sqlite") as db:
        db.create_collection("biomedical", 128)
        records = [
            ("s1", "Marker zapalny IL-6 i odpowiedź immunologiczna",
             biomedical_metadata("synthetic", "example-1", evidence_type="simulation", organism="Homo sapiens")),
            ("s2", "Wyniki eksperymentu dotyczącego markerów zapalnych",
             biomedical_metadata("synthetic", "example-2", evidence_type="simulation", organism="Homo sapiens")),
            ("s3", "Analiza proteomiczna próbek komórkowych",
             biomedical_metadata("synthetic", "example-3", evidence_type="simulation", organism="Mus musculus")),
        ]
        for doc_id, content, metadata in records:
            db.upsert("biomedical", doc_id, content, hash_embed(content), metadata)
        db.connect("biomedical", "s2", "s1", "supports", {"method": "synthetic-example"})
        db.build_hnsw("biomedical", m=4, ef_construction=16)
        query = "markery zapalne"
        results = db.search_hybrid(
            "biomedical", hash_embed(query), query,
            where={"organism": "Homo sapiens"}, limit=3,
        )
        for result in results:
            print(result["id"], result["metadata"]["source_id"], result["signals"])
            print("  evidence:", result["evidence_links"])
            print("  sha256:", db.get("biomedical", result["id"])["content_sha256"])
        print("No real publications or patient records are included in this demo.")
