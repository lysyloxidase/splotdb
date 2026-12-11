"""Simple, auditable metadata conventions for public biomedical evidence.

Identifiers are syntactically checked, NOT verified against PubMed or DOI
registries. Do not treat metadata as proof of scientific validity.
"""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any, Mapping


_SOURCE_TYPE = re.compile(r"^[a-z][a-z0-9_.-]{1,63}$")
_PMCID = re.compile(r"^PMC[0-9]+$", flags=re.IGNORECASE)
_DOI = re.compile(r"^10\.[0-9]{4,9}/\S+$", flags=re.IGNORECASE)
_RESERVED = {
    "source_type", "source_id", "pmid", "pmcid", "doi", "evidence_type",
    "organism", "data_version", "embedding_model", "retrieved_at",
}


def biomedical_metadata(
    source_type: str,
    source_id: str,
    *,
    pmid: str | None = None,
    pmcid: str | None = None,
    doi: str | None = None,
    evidence_type: str | None = None,
    organism: str | None = None,
    data_version: str | None = None,
    embedding_model: str | None = None,
    retrieved_at: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return flat provenance fields for filtering and reproducibility.

    Example source types: pubmed, europe_pmc, geo, pride, clinicaltrials,
    synthetic. Use DOI/PMID/PMCID only when known from the source.
    """
    if not isinstance(source_type, str) or not _SOURCE_TYPE.fullmatch(source_type):
        raise ValueError("source_type must be a lowercase source identifier (2-64 characters)")
    if not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 256:
        raise ValueError("source_id must be a non-empty source identifier")
    if pmid is not None and (not isinstance(pmid, str) or not re.fullmatch(r"[0-9]+", pmid)):
        raise ValueError("pmid must contain digits only")
    if pmcid is not None and (not isinstance(pmcid, str) or not _PMCID.fullmatch(pmcid)):
        raise ValueError("pmcid must have the form PMC12345")
    if doi is not None and (not isinstance(doi, str) or not _DOI.fullmatch(doi)):
        raise ValueError("doi must have a valid DOI-like syntax")
    if retrieved_at is not None:
        if not isinstance(retrieved_at, str):
            raise ValueError("retrieved_at must be an ISO-8601 timestamp")
        try:
            datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("retrieved_at must be an ISO-8601 timestamp") from exc

    values: dict[str, Any] = {"source_type": source_type, "source_id": source_id.strip()}
    optionals = {
        "pmid": pmid, "pmcid": pmcid.upper() if pmcid is not None else None,
        "doi": doi, "evidence_type": evidence_type, "organism": organism,
        "data_version": data_version, "embedding_model": embedding_model,
        "retrieved_at": retrieved_at,
    }
    for key, value in optionals.items():
        if value is not None:
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError(f"{key} must be a non-empty string")
            values[key] = value.strip()

    if extra:
        if not isinstance(extra, Mapping) or any(not isinstance(key, str) for key in extra):
            raise ValueError("extra must have string keys")
        if _RESERVED.intersection(extra):
            raise ValueError("extra cannot replace reserved provenance fields")
        values.update(extra)
    return values
