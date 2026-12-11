# SplotDB PubMed Pilot v0.1 — import i lokalne Live Evidence

Nowy, **oddzielny** indeks PubMed. Nie narusza `runs/scifact_index/splot.db`. Nie pobiera całego PubMed, lecz ograniczoną próbkę do 500 rekordów na zapytanie. Wykorzystuje **oficjalne NCBI E-utilities** (ESearch + EFetch). Zapisuje oryginalny PMID, DOI, tytuł, abstrakt, rok, czas pobrania, źródło i zapytanie. Brak adnotacji zawsze oznacza `NOT_ANNOTATED`.

## Instalacja

```bash
cd ~/Desktop/splotdb_project
source .venv/bin/activate
python -m pip install -e '.[ml]'
python -m unittest discover -s tests -p 'test_splotdb_pubmed_pilot_v01.py' -v
```

## 1. Pobierz 100 abstraktów

Wprowadź własny prawdziwy adres e-mail (jest wymagany w zasadach dostępu NCBI; **nie wpisuj go do tego czatu**). Podstaw swój adres w poleceniu `export` poniżej. Nie używaj przykładowego adresu.

```bash
export NCBI_EMAIL='TWOJ_PRAWDZIWY_ADRES_EMAIL'

python tools/splotdb_pubmed_ingest_v01.py fetch \
  --query 'amyotrophic lateral sclerosis AND mitochondria' \
  --max-results 100 --prepare-only

python tools/splotdb_pubmed_ingest_v01.py fetch \
  --query 'amyotrophic lateral sclerosis AND mitochondria' \
  --max-results 100
```

NCBI: limit 3 żądań/s bez API key, 10/s z key. Ten skrypt jest celowo wolniejszy (co najmniej 0,5 sekundy między żądaniami, retry po 429/5xx). Opcjonalnie klucz jako zmienna środowiskowa `NCBI_API_KEY`. Ustaw `NCBI_EMAIL`, jeśli nie chcesz podawać e-maila w historii terminala. Zwrócone rekordy bez abstraktu są pomijane. Zapis `data/pubmed_pilot/papers.jsonl` jest atomowy; kolejne pobrania dopisują tylko nowe PMID. Nie ma automatycznych cyklicznych pobrań.

## Odśwież istniejące publikacje

`fetch` dopisuje nowe PMID. Do ponownego sprawdzenia zapisanych publikacji użyj
`refresh`, który pobiera te same PMID, bez ponawiania wyszukiwania:

```bash
python tools/splotdb_pubmed_ingest_v01.py refresh \
  --input data/pubmed_pilot/papers.jsonl \
  --output data/pubmed_pilot/papers_refreshed.jsonl --prepare-only
python tools/splotdb_pubmed_ingest_v01.py refresh \
  --input data/pubmed_pilot/papers.jsonl \
  --output data/pubmed_pilot/papers_refreshed.jsonl
python tools/splotdb_pubmed_ingest_v01.py index \
  --input data/pubmed_pilot/papers_refreshed.jsonl
```

Wybierz nieistniejący plik wyjściowy. Oryginał pozostaje zachowany, a błąd
pobierania nie publikuje częściowego wyniku. Rekordy pominięte przez NCBI lub
pozbawione abstraktu zachowują poprzednią treść i czas pobrania ze statusem
`NOT_RETURNED_RETAINED`. Zmiana tekstu ustawia `NOT_ANNOTATED` i
`source_refresh.annotations_require_review`; własne pola i poprzedni status
adnotacji pozostają zapisane. Kolejne odświeżenie nie kasuje potrzeby przeglądu.
Po ręcznej weryfikacji tekstu i etykiet usuń ten znacznik lub ustaw go na `false`.
Sprawdź podsumowanie i plik przed dalszym użyciem. Po indeksowaniu uruchom
ponownie serwer Live Evidence. Wyniki pokazują datę pobrania i informację
o zachowaniu starszej wersji po nieudanym odświeżeniu.

## 2. Wygeneruj embeddingi i HNSW

```bash
python tools/splotdb_pubmed_ingest_v01.py index --prepare-only
python tools/splotdb_pubmed_ingest_v01.py index --batch-size 16
python tools/splotdb_pubmed_ingest_v01.py inspect
```

Ten krok używa `sentence-transformers/all-MiniLM-L6-v2`, czyli tego samego embedding model co SciFact. Oddzielna baza jest zapisana jako `runs/pubmed_pilot/splot.db`, kolekcja `pubmed`. Ponowne uruchomienie pomija ponowne obliczanie embeddingów dla identycznego tekstu, aktualizuje zmienione metadane i odtwarza HNSW po zmianach tekstu. W razie przerwania indeksowania uruchom `index` ponownie.

## 3. Uruchom lokalne Live Evidence na PubMed

Zatrzymaj poprzedni serwer przez `Ctrl+C`, jeśli wciąż jest uruchomiony. Nowy serwer domyślnie korzysta z portu **8766**, więc nie ma konfliktu z wcześniejszym `8765`.

```bash
python tools/splotdb_live_pubmed_v01.py --prepare-only
python tools/splotdb_live_pubmed_v01.py --serve --device mps
```

W przeglądarce otwórz **http://127.0.0.1:8766**. Albo pojedyncze zapytanie:

```bash
python tools/splotdb_live_pubmed_v01.py \
  --claim 'Mitochondrial dysfunction contributes to amyotrophic lateral sclerosis.' \
  --device mps
```

Pipeline: HNSW+BM25 -> RRF -> MedCPT -> top 5 -> detektor na abstrakcie -> Stance na automatycznie dobranych zdaniach. Checkpointy są identyczne jak w SciFact: osobny detektor oraz *stary* stance baseline (v0.3 nie udowodnił uogólniającej poprawy). Oryginalna baza PubMed otwierana wyłącznie read-only i kopiowana do tymczasowego snapshotu; moduł SplotDB działa na tej kopii, która jest usuwana po wyjściu.

## Zakres i ograniczenia

- To **zamknięty lokalny pilot** 100-500 abstraktów. Nie jest to pełny ani aktualizowany w czasie rzeczywistym PubMed. Pobieranie nowych publikacji wymaga świadomego uruchomienia `fetch` + `index` + restartu Live Evidence.
- Nie pokazujemy progów detektora jako pewności naukowej; SUPPORT / REFUTE / INSUFFICIENT_EVIDENCE / UNCERTAIN to **niezweryfikowane predykcje**. Nigdy nie zmieniamy `NOT_ANNOTATED` na negatywną etykietę tylko dlatego, że brak adnotacji.
- Wyniki nie nadają się do decyzji klinicznych ani automatycznego zapisu w grafie jako fakty.
- Abstrakt nie zastępuje pełnego artykułu. Metadane mogą nie zawierać wszystkich korekt i wycofań; sprawdzaj aktualny status publikacji na PubMed.
- Nie rozpowszechniaj hurtowo abstraktów bez sprawdzenia praw wydawców; metadane bibliograficzne i tekst abstraktu nie są równoznaczne z licencją na redystrybucję.
- Nie uruchamiaj lokalnego serwera za publicznym proxy ani tunelem. Nie wymaga żadnych uprawnień do istniejącego indeksu SciFact.
- Eksperyment nie dostarcza metryk accuracy dla nowych twierdzeń bez niezależnych etykiet referencyjnych.

## Testy

Testy jednostkowe są offline i mockują NCBI; obejmują XML z sekcjami, DOI, brak abstraktu, duplikaty, retrakcje, walidację danych i test nowego indeksu na syntetycznych embeddingach, jeśli pakiet SplotDB jest dostępny. Testy nie wykonują rzeczywistych żądań NCBI ani pełnej inferencji modeli. Obejmują również odświeżanie, zachowanie źródła, ochronę istniejących wyników i konieczność przeglądu adnotacji po zmianie tekstu.
