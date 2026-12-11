# SplotDB Evidence Query/API v0.1 — lokalny prototyp

**Co robi:** wpisujesz nowe anglojęzyczne twierdzenie biomedyczne. Silnik wykonuje prawdziwe wyszukiwanie na **już zaindeksowanych 5183 abstraktach SciFact**, MedCPT, detektor pełnego abstraktu, wybór 3 zdań i klasyfikator SUPPORT/REFUTE. W przeglądarce dostajesz 5 dokumentów, źródłowe fragmenty, identyfikator SciFact i wyraźne ostrzeżenia o niepewności. Udostępnia też lokalne `POST /api/query` i `GET /api/health`.

**Czego nie robi:** nie przeszukuje bieżącego PubMed, nie pobiera nowych publikacji, nie tworzy zweryfikowanych faktów, nie aktualizuje trwałego grafu, nie zastępuje lekarza/naukowej oceny. Nie mierzy dokładności na nowych zapytaniach, ponieważ brak ich adnotacji. Modele pochodzą z wcześniej trenowanego SciFact; jako punkt odniesienia używamy **starego** checkpointu Stance, gdyż v0.3 nie wykazał uogólniającej przewagi na HealthVer.

## Wymagania

Uruchom z `~/Desktop/splotdb_project` w dotychczasowym `.venv` i z zainstalowanymi pakietami `torch`, `transformers`, `sentence-transformers` oraz istniejącym modułem `splotdb`. W projekcie muszą być:

- `benchmarks/benchmark_scifact_end_to_end.py` i `benchmarks/scifact_e2e_common.py` (z poprzedniego pakietu end-to-end),
- `runs/scifact_index/splot.db` (5183 rekordy, HNSW aktualny),
- `data/scifact_official/data/corpus.jsonl`,
- `runs/scifact_detection_train_20261114_220614/best_model`,
- `runs/scifact_evidence_train_20261114_185020/best_model`.

Skrypt ładuje modele z lokalnych katalogów lub Hugging Face (pierwsze użycie modelu może korzystać z Internetu). Nie udostępnia SplotDB w publicznej sieci — serwer wiąże się wyłącznie do `127.0.0.1` i nie konfiguruje CORS.

## Instalacja i testy

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_live_evidence_v01.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_live_evidence_v01.py' -v
python tools/splotdb_live_evidence_v01.py --prepare-only
```

## Wariant A: przeglądarka — polecany

```bash
python tools/splotdb_live_evidence_v01.py --serve --device mps
```

Po uruchomieniu otwórz **http://127.0.0.1:8765** w przeglądarce. Możesz wprowadzać kolejne twierdzenia, bez ponownego ładowania modeli za każdym razem. Zatrzymaj serwer `Ctrl+C`.

## Wariant B: pojedyncze zapytanie w terminalu

```bash
python tools/splotdb_live_evidence_v01.py \
  --claim 'Vitamin D supplementation reduces respiratory infection risk.' \
  --device mps
```

Skrypt zapisuje pełną odpowiedź JSON w `runs/live_evidence_query_YYYYMMDD_HHMMSS.json`. Opcjonalnie `--output runs/moje_zapytanie.json` lub `--top-docs 3`.

## Kontrakt semantyczny API

`POST /api/query` z JSON: `{"claim":"Vitamin D supplementation reduces respiratory infection risk."}`. Wynik:

- `query` — dokładne zapytanie,
- `results[].doc_id/title/abstract/selected_text/selected_sentence_ids` — lokalna publikacja i fragmenty,
- `results[].prediction` — predykcja modelu `SUPPORT`, `REFUTE`, `INSUFFICIENT_EVIDENCE` lub `UNCERTAIN`, **nie potwierdzony fakt**,
- `results[].historical_forced_prediction` — historyczna decyzja z progiem .5, tylko diagnostyczna,
- `results[].reference_label=NOT_ANNOTATED` — nie znamy etykiety referencyjnej dla nowego twierdzenia,
- `results[].evidence_score_uncalibrated` i `stance_scores_uncalibrated` — wyniki modeli, **nie skalibrowana wiarygodność naukowa**,
- `claim_truth_status=NOT_ESTABLISHED` — system nie nadaje twierdzeniu globalnego statusu prawdy.

Próg detektora .5 to historyczna konfiguracja, nie próg bezpieczeństwa. Dodatkowa reguła `UNCERTAIN` (gdy NLI uzna neutralność za klasę najsilniejszą) jest eksperymentalną heurystyką, nie walidowanym sposobem zmniejszania ryzyka. SplotDB nie jest gotowy do zastosowań klinicznych.

## Ochrona danych

Oryginalny SQLite otwierany jest tylko do odczytu, a następnie kopiowany za pomocą `sqlite3.backup` do katalogu tymczasowego. Obiekt `SplotDB` działa **wyłącznie na tej kopii** (jego konstruktor może wykonywać modyfikacje schematu). Po zakończeniu kopia jest usuwana. Serwer używa standardowej biblioteki Pythona, wiąże się do `127.0.0.1`, weryfikuje typ i rozmiar JSON, ogranicza tekst zapytania i odrzuca niezgodne `Origin`. W tej wersji nie ma endpointu zapisu, eksportu do grafu ani uwierzytelniania. **Nie wystawiaj tego serwera przez tunel lub reverse proxy.**

## Ograniczenia testów

Testy jednostkowe sprawdzają obsługę zapytań, strukturę odpowiedzi, logikę decyzji i wykonanie na sztucznym mocku. **Pełny pipeline nie był uruchamiany na Twoim Macu ani checkpointach**, które pozostają lokalnie u Ciebie. Jeśli pojawi się błąd lub brak pamięci MPS, pokaż cały stack trace; nie zwiększaj automatycznie limitu pamięci GPU.
