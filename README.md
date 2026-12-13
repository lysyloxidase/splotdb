# SplotDB

Lokalny prototyp badawczy: SQLite, wyszukiwanie wektorowe (dokładne i HNSW),
BM25, relacje między dokumentami oraz narzędzia analizy abstraktów PubMed.
Wersja biblioteki: 0.3.0. Wersje narzędzi Clinical Evidence, PICO i benchmarków
są niezależne od wersji biblioteki.

## Instalacja

Wymagany jest **Python 3.10 lub nowszy** z SQLite obsługującym FTS5.
Sprawdź `python3 --version`; systemowy Python na macOS może być starszy.
Jeżeli masz już środowisko projektu, aktywuj je przez `source .venv/bin/activate`.
W nowym środowisku wykonaj poniższe polecenia z katalogu projektu, używając
obsługiwanej wersji interpretera:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python tools/run_tests.py
```

Rdzeń i testy offline nie wymagają modeli ani dodatkowych pakietów wykonawczych.
Opcjonalnie:

```bash
python -m pip install -e '.[fast]'        # przyspieszenie HNSW przez NumPy
python -m pip install -e '.[ml]'          # embeddingi i modele NLI/MedCPT
python -m pip install -e '.[ml,compare]'  # dodatkowo Chroma i Qdrant
```

Polecenie testowe obejmuje `tests/` i osobny zestaw audytu zaślepionego.
Testy korzystają z lokalnych plików źródłowych/fixture; nie pobierają modeli ani danych.
Narzędzia w `tools/`, benchmarki i dane uruchamia się z kopii projektu;
pakiet wheel zawiera bibliotekę `splotdb` i jej serwer.

## Biblioteka i API

```python
from splotdb import SplotDB, hash_embed

with SplotDB("example.db") as db:
    db.create_collection("papers", dimensions=128)
    db.upsert("papers", "1", "Cell metabolism", hash_embed("Cell metabolism"),
              {"source": "example"})
    db.build_hnsw("papers")
    hits = db.search_hybrid("papers", hash_embed("cell"), "cell", limit=5,
                            min_keyword_results=1)
    print(hits)
```

`hash_embed` to deterministyczna reprezentacja słów do demonstracji.
Wyszukiwanie semantyczne wymaga embeddingów z modelu. Po zmianie dokumentów
przez `upsert` lub `delete` trzeba przebudować HNSW. `update_metadata` zastępuje
same metadane, zachowując wektor i aktualność indeksu. Wyszukiwanie ANN i hybrydowe
czyta spójny snapshot podczas równoległych zapisów z osobnego połączenia SQLite.
Współdzielenie jednej instancji między wątkami nadal wymaga zewnętrznej blokady. Filtr `{ "field": null }`
w API pasuje do jawnego `null`, a nie do dokumentów bez tego pola.

```bash
python -m splotdb.server --db example.db --port 8765
# Po instalacji działa również: splotdb-server --db example.db
```

Podstawowe endpointy: `GET /health`, `/collections`, `/documents`, `/stats`,
`/neighbors`, `/indexes/hnsw`; `POST /collections`, `/documents`, `/links`,
`/indexes/hnsw`, `/search`, `/search/approx`, `/search/keyword`, `/search/hybrid`;
`DELETE /documents`. Żądania POST/DELETE wymagają `Content-Type: application/json`.
Limit treści wynosi 2 MiB. API odrzuca obce nagłówki Origin; bez tokenu wymaga
lokalnego Host. Przy nasłuchiwaniu poza localhost wymagany jest `--token` oraz
nagłówek `Authorization: Bearer TOKEN`. To serwer deweloperski bez TLS.

Wyszukiwanie dokładne skanuje kolekcję, ale zatrzymuje tylko top-k wyników.
Filtry metadanych w ANN korzystają z wyszukiwania dokładnego. HNSW jest
przybliżony i przechowuje graf oraz wektory w pamięci. Wyniki BM25 używają
statystyk wspólnej tabeli FTS dla kolekcji. Wyniki fuzji nie są prawdopodobieństwami.

## PubMed i analiza dowodów

```bash
python tools/splotdb_pubmed_ingest_v01.py inspect
python tools/splotdb_clinical_evidence_v02.py \
  --papers data/pubmed_pilot/papers.jsonl --output runs/clinical_new_audit
python tools/splotdb_live_clinical_v02.py --prepare-only
python tools/splotdb_live_clinical_v02.py --serve --device auto
```

Interfejs Clinical Evidence: `http://127.0.0.1:8768`.
Tryb live wymaga lokalnej bazy PubMed z aktualnym HNSW i checkpointów wskazanych
przez `--detector` oraz `--stance`. `--prepare-only` sprawdza pliki i indeks;
nie potwierdza możliwości załadowania wag. Pierwsze uruchomienie modeli może
wymagać pobrania ich plików. Serwer analizuje kopię SQLite; katalog wyjściowy
audytu musi być nowy.

Indeksowanie aktualizuje również zmienione metadane w JSONL przy identycznym
tytule i abstrakcie, bez ponownego liczenia embeddingów. `fetch` nadal dodaje
nowe PMID; ponowne pobranie nie zastępuje automatycznie istniejących rekordów.
Polecenie `refresh` odświeża zapisane PMID do **nowego pliku**, zachowując źródło
i oznaczając rekordy, których nie udało się odświeżyć. Instrukcja poniżej
opisuje także ponowne indeksowanie i przegląd adnotacji po zmianie tekstu.

| Obszar | Dokumentacja |
| --- | --- |
| Pobieranie i indeks PubMed | [PubMed pilot](README_PUBMED_PILOT.md) |
| Typ badania i wynik abstraktu | [Clinical Evidence v0.2](README_CLINICAL_EVIDENCE_v02.md) |
| Ekstrakcja liczb | [Quantitative Evidence v0.2](README_QUANTITATIVE_EVIDENCE_v02.md) |
| Łączenie statystyk | [Outcome Linking](README_OUTCOME_LINKING_v01.md) |
| Przegląd PICO | [PICO Review](README_PICO_REVIEW_v01.md) |
| Odzyskiwanie dodatkowych estymat | [Effect Recovery](README_EFFECT_RECOVERY_v01.md) |
| Ewaluacja i pochodzenie etykiet | [Evidence Evaluation](README_evidence_evaluation_v03.md) |
| Audyt zaślepiony | [Blind Audit](splotdb_blind_evidence_audit_v02/README_splotdb_blind_audit_v02.md) |

Starsze instrukcje rozpakowywania ZIP opisują historyczne aktualizacje.
W kompletnej kopii projektu nie trzeba ponownie rozpakowywać tych paczek.

## Integralność danych i dowodów (poprawki audytu P0, grudzień 2026)

Zmiany zachowania, które trzeba znać przy pracy z istniejącymi bazami i plikami. Stare bazy migrują się automatycznie przy pierwszym otwarciu; nowe kolumny dostają wartość NULL.

- **Przestrzeń embeddingów.** `create_collection(name, dims, embedding_space=...)` zapisuje, z jakiego modelu pochodzą wektory. Identyfikator buduje `splotdb.embedding_space_id(model, dims)`, np. `sentence-transformers/all-MiniLM-L6-v2#dim=384;norm=l2`.
  - Jeśli `upsert` i wyszukiwania podają `embedding_space=`, wektory z innej przestrzeni o tym samym wymiarze są odrzucane (HTTP 400). Wywołanie bez parametru nadal przechodzi.
  - Przestrzeń zapisują: ingest PubMed, budowa indeksu SciFact (`benchmark_scifact_biomedical`) i `biomedical_compare`.
  - Przestrzeń sprawdzają: Live PubMed, Live Evidence oraz benchmarki odpytujące indeks SciFact.
  - Istniejące kolekcje bez zapisanej przestrzeni działają dalej. Przestrzeń dostaną przy najbliższym `index` albo przebudowie indeksu.
- **Filtry metadanych** porównują typy jak w JSON: `True` nie jest już równe `1`, a `False` nie jest równe `0`.
- **Relacje dowodowe.**
  - Krawędź pamięta hashe treści obu dokumentów. Po zmianie treści któregoś z nich jest oznaczona `stale: true` i nie wpływa na ranking.
  - Bonus `graph_weight` daje wyłącznie relacja pozytywna (`supports`, `corroborates`, `replicates`, `confirms`) z `properties["verification"]` równym `curated` albo `verified`.
  - Krawędzie bez weryfikacji, w tym wszystkie utworzone przed tą wersją, są tylko wyjaśnieniem. Aby przywrócić bonus, trzeba je ponownie dodać przez `connect()` po sprawdzeniu.
  - `linked_from` i `evidence_links` podają `direction`, `verified` i `stale`. Sygnał `graph_bonus` oznacza, że bonus faktycznie zadziałał.
- **HNSW.** Przy każdej przebudowie rośnie generacja indeksu, więc inne połączenia przestają używać starego cache. Brak indeksu i nieaktualny indeks mają osobne wyjątki: `HNSWIndexMissing` i `HNSWIndexStale`.
- **FTS5** przelicza indeks tylko wtedy, gdy zmienia się tekst, identyfikator albo kolekcja; zmiana samych metadanych go nie dotyka.
- **Ingest PubMed.**
  - Baza zapisuje faktyczną tożsamość modelu wraz z odciskiem przestrzeni (embedding stałego zdania testowego). Model o tej samej nazwie, ale o zmienionych wagach, zostanie odrzucony.
  - Zduplikowany PMID w odpowiedzi NCBI jest zgłaszany, a jeśli jego kopie się różnią, przerywa odświeżanie.
  - Zmiana statusu retrakcji lub typów publikacji wymaga ponownego przeglądu adnotacji i zostaje zapisana w `source_refresh.evidence_invalidated`.
- **Live Evidence (SciFact)** przy starcie sprawdza, czy zbiór ID i tekstów w korpusie zgadza się z bazą, oraz weryfikuje hashe z manifestu. Ścieżka podana w `--manifest` musi istnieć.
- **Nowe wersje narzędzi.** Poprzednie wersje zostają bez zmian, bo ich wyniki są przypięte hashami.
  - `splotdb_pico_review_v02.py` wymaga jednoznacznego cytatu. Przy wielu wystąpieniach trzeba podać `start`.
  - `splotdb_outcome_linking_v02.py` liczy `estimate_validity` względem faktycznie dołączonego przedziału i obsługuje rodzaje z Quantitative Evidence v0.3.

## Powtarzalne benchmarki

Import `biomedical_compare` i `diagnose_splot` nie uruchamia modeli, pobierania
ani zapisu. Sprawdzenie wejścia i diagnostyka lokalnego indeksu:

```bash
python benchmarks/biomedical_compare.py --prepare-only
python benchmarks/diagnose_splot.py --db runs/scifact_index/splot.db \
  --collection scifact --query-file data/scifact/queries.jsonl --prepare-only
python benchmarks/diagnose_splot.py --db runs/scifact_index/splot.db \
  --collection scifact --query-file data/scifact/queries.jsonl \
  --offline --output runs/scifact_diagnostics_new.json
```

Diagnostyka pracuje na tymczasowej kopii SQLite obejmującej WAL. Porównanie baz
uruchamia się przez `python benchmarks/biomedical_compare.py --offline`;
brakujący zbiór NFCorpus można pobrać przez jawne `--download`.
`--offline` dotyczy modelu, a `--prepare-only` nie pobiera ani nie zapisuje plików.
Oba narzędzia przyjmują `--revision` modelu i zapisują wersje pakietów, parametry
oraz SHA-256 wejścia. Nieznana rewizja modelu jest zapisana jako `null`.
Wyniki trafiają do nowego pliku lub katalogu; istniejące wyniki są chronione.
Porównanie używa różnych konfiguracji silników (Qdrant działa w pamięci),
więc nie stanowi kontrolowanego porównania identycznych indeksów HNSW.

[Constraints macOS ARM64 / Python 3.14](requirements/macos-arm64-py314.txt)
zapisują wersje zależności obecnego, sprawdzonego środowiska. Można je zastosować
przez `python -m pip install -e '.[ml,compare]' -c requirements/macos-arm64-py314.txt`.
To zapis konkretnej platformy, nie uniwersalny lockfile; czysta instalacja
z tych constraints nie została jeszcze zweryfikowana.

## Ograniczenia i utrzymanie

Predykcje modeli i reguły ekstrakcji nie ustanawiają prawdy klinicznej.
`NOT_ANNOTATED`, `UNCERTAIN` i `INSUFFICIENT_EVIDENCE` mają różne znaczenia;
nie należy utożsamiać braku etykiety z negatywnym wynikiem. SciFact/HealthVer
były wielokrotnie analizowane; historyczne metryki mają charakter eksploracyjny.
Potrzebne są osobne, niezależne dane do oceny jakości i kalibracji.

Kod produkcyjny, skrypty eksperymentalne i historyczne artefakty pozostają
oddzielnymi częściami tego prototypu. `runs/` zawiera bazy i checkpointy,
`data/` korpusy, `reports/` wyniki analiz. Nie usuwaj ich podczas aktualizacji.
Po zmianie kodu działający serwer trzeba ponownie uruchomić.

Audyt techniczny i lista poprawek: [raport z 2026-12-04](reports/project_audit_20261204/audit.txt).
Dalsze poprawki i weryfikacja: [raport z 2026-12-05](reports/project_followup_20261205/audit.txt).
