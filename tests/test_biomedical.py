import hashlib
from pathlib import Path
import tempfile
import unittest

from splotdb import SplotDB, biomedical_metadata


class BiomedicalTests(unittest.TestCase):
    def test_provenance_fields_are_filterable(self):
        metadata = biomedical_metadata(
            "europe_pmc", "PMC12345", pmcid="pmc12345", evidence_type="review",
            organism="Homo sapiens", embedding_model="local-multilingual-model",
            retrieved_at="2026-11-07T12:00:00Z",
        )
        self.assertEqual(metadata["pmcid"], "PMC12345")
        with tempfile.TemporaryDirectory() as directory:
            with SplotDB(Path(directory) / "bio.db") as db:
                db.create_collection("literature", 3)
                db.upsert("literature", "sample", "A synthetic biomedical example", [1, 0, 0], metadata)
                result = db.search("literature", [1, 0, 0], where={"organism": "Homo sapiens"})
                self.assertEqual(result[0]["id"], "sample")
                expected_hash = hashlib.sha256("A synthetic biomedical example".encode()).hexdigest()
                self.assertEqual(db.get("literature", "sample")["content_sha256"], expected_hash)

    def test_provenance_rejects_unreliable_identifiers(self):
        with self.assertRaises(ValueError):
            biomedical_metadata("pubmed", "x", pmid="not-a-number")
        with self.assertRaises(ValueError):
            biomedical_metadata("pubmed", "x", doi="not-a-doi")
        with self.assertRaises(ValueError):
            biomedical_metadata("pubmed", "x", extra={"source_id": "forged"})


if __name__ == "__main__":
    unittest.main()
