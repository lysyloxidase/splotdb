# SplotDB Evidence Detection v0.1 — research-only

## Cel

Niezależny binarny detektor rozpoznaje, czy w **cytowanym abstrakcie SciFact** istnieje adnotacja dowodowa (`ANNOTATED_EVIDENCE`) czy jej nie ma (`NO_ANNOTATED_EVIDENCE`). Drugi skrypt łączy detektor z **istniejącym** checkpointem klasyfikacji `SUPPORT`/`REFUTE` i porównuje dwuetapową predykcję z dotychczasową trzyklasową.

**To nie jest pełne fact-checking ani klasyfikacja prawdy naukowej.** Brak adnotacji w cytowanym abstrakcie ≠ brak dowodu w nauce. Dane ewaluacyjne podają z góry pary claim–document; SplotDB HNSW/BM25 i MedCPT nie są tu wykonywane. Przewidywane prawdopodobieństwa nie są skalibrowane.

## Wymagane pliki lokalne

- `data/scifact_official/data/claims_train.jsonl`
- `data/scifact_official/data/claims_dev.jsonl` (opcjonalne do późniejszej eksploracji)
- `data/scifact_official/data/corpus.jsonl`
- `runs/scifact_evidence_train_20261114_185020/best_model/` (dotychczasowy model stance)

Wymagane pakiety `torch` i `transformers`, które były już używane w poprzednich eksperymentach. ZIP zawiera tylko skrypty; nie zawiera wag modeli ani danych SciFact.

## 1. Wgraj ZIP do projektu

```
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_evidence_detection_v01.zip -d .
```

Zawartość: `benchmarks/scifact_detection_common.py`, `benchmarks/train_scifact_evidence_detector.py`, `benchmarks/evaluate_scifact_two_stage.py`, `tests/test_scifact_detection.py`.

## 2. Uruchom testy i audyt danych bez GPU

```
python -m unittest discover -s tests -p test_scifact_detection.py -v
python benchmarks/train_scifact_evidence_detector.py --dry-run
```

Dla pełnego zbioru powinno wyjść ok. 809 twierdzeń, ok. 919 znanych par (różnice tylko gdy lokalny zbiór był modyfikowany). Trening zostanie podzielony na grupy twierdzeń 80/20 przy `seed=42`, `val_fraction=0.2` — tak samo jak wcześniejszy trening stance. Nie dzielimy przykładów jednego twierdzenia między train i holdout.

## 3. Wstępny smoke test (opcjonalny)

```
python benchmarks/train_scifact_evidence_detector.py --limit-claims 100 --epochs 1 --batch-size 8 --max-length 256 --device mps
```

To tworzy osobny folder. Nie wykorzystuj takiego małego modelu do oceny jakości. Jeśli brakuje któregoś labelu w losowym podziale, użyj więcej claims.

## 4. Pełny trening detektora

```
python benchmarks/train_scifact_evidence_detector.py --epochs 3 --batch-size 8 --max-length 256 --seed 42 --device mps
```

W konsoli zobaczysz `BASELINE`, a następnie pomiary po każdej epoce. Zapisany zostanie model z największym Macro-F1 na wewnętrznym holdoucie. Zapisane pliki (lokalnie):

- `runs/scifact_detection_train_YYYYMMDD_HHMMSS/best_model/` (wagi i tokenizer)
- `summary.json`, `split.json`, `holdout_baseline.csv`, `holdout_best.csv`

**Metoda:** używamy istniejącej, trzywyjściowej głowicy NLI (contradiction/entailment/neutral) i szkolimy ją *wyłącznie* do rozpoznawania binarnego: `P(EVIDENCE) = P(contradiction) + P(entailment)`. Zapobiega to losowej reinicjalizacji głowicy. Nie interpretuj pierwszych dwóch wyjść tego detektora jako kierunku dowodu po treningu; kierunek ustala osobny checkpoint stance.

## 5. Porównanie pipeline 3-klasowego vs 2-etapowego

Skopiuj dokładny folder z linii `FINISHED: runs/scifact_detection_train_...` i użyj go jako `--run-dir`:

```
python benchmarks/evaluate_scifact_two_stage.py \
  --run-dir runs/scifact_detection_train_TUTAJ_DATA \
  --split holdout \
  --device mps --batch-size 8 --max-length 256 \
  --stance-model runs/scifact_evidence_train_20261114_185020/best_model
```

Wyniki w `runs/scifact_two_stage_holdout_.../summary.json` i `per_pair.csv`. Testujemy stały próg detektora `0.5`, bez wyszukiwania najlepszego progu na holdoucie. Porównanie odbywa się na tych samych znanych parach.

Możliwa **dodatkowa ewaluacja eksploracyjna** na oficjalnym `dev` (był już wielokrotnie analizowany; nie jest świeżym blind testem):

```
python benchmarks/evaluate_scifact_two_stage.py \
  --run-dir runs/scifact_detection_train_TUTAJ_DATA \
  --split dev --device mps
```

## Ważne ograniczenia

1. Wcześniejszy model stance był już wybierany według **tego samego wewnętrznego holdoutu** (seed=42). Dwuetapowa ewaluacja na tym zbiorze to eksperyment rozwojowy, nie niezależne potwierdzenie. Checkpoint detektora również jest wybierany na holdoucie.
2. Osobny detektor nie widzi prawdziwej etykiety przy predykcji; wynik binarny decyduje, czy dopuścić wynik stance, nie przepuszczamy złotych przykładów z góry.
3. `NO_ANNOTATED_EVIDENCE` oznacza *cytowany dokument bez adnotacji* — nie wyklucza dowodów w pełnym tekście/innym artykule.
4. Następnym etapem, dopiero jeśli wyniki będą przekonujące, jest porównanie na odłożonym zbiorze spoza aktualnego cyklu eksperymentów, a później rzeczywista integracja z wyszukiwaniem Hybrid → MedCPT → Evidence Sentence Selection → Evidence Detection → Stance.
5. Ten kod niczego nie zmienia w SQLite i nie wysyła danych klinicznych.

## Co przesłać do analizy

Wklej w rozmowie linie `FINISHED` z treningu i `DETECTOR`, `STANCE-ONLY`, `TWO-STAGE` z ewaluacji, najlepiej razem z `summary.json`.
