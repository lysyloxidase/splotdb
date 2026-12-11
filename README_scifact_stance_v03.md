# SplotDB — Evidence Stance v0.3

Dwa nowe moduły badawcze, bez nadpisywania kodu ani wyników poprzednich eksperymentów:

- `benchmarks/train_scifact_stance_v03.py` — trening tylko SUPPORT/REFUTE na **oznaczonych grupach zdań dowodowych** oficjalnego SciFact `claims_train.jsonl`; żadnych przykładów neutralnych ani losowo wybranych artykułów.
- `benchmarks/evaluate_scifact_stance_e2e_v03.py` — odczytuje **istniejący** E2E Top-5 `per_doc.csv`; zachowuje te same dokumenty, kolejność, wybrane zdania i wynik detektora; ponownie ocenia wybrane fragmenty nowym modelem. Nie wykonuje wyszukiwania i nie modyfikuje SplotDB SQLite.
- `benchmarks/scifact_stance_v03_common.py` — wspólna logika przygotowania danych i metryk.
- `tests/test_scifact_stance_v03.py` — 9 testów jednostkowych.

## 1. Instalacja w istniejącym projekcie

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_stance_v03.zip -d .
python -m unittest discover -s tests -p 'test_scifact_stance_v03.py' -v
python benchmarks/train_scifact_stance_v03.py --dry-run
```

Dane oczekiwane:
`data/scifact_official/data/{claims_train.jsonl,claims_dev.jsonl,corpus.jsonl}`.

## 2. Lokalny trening na Macu MPS

```bash
python benchmarks/train_scifact_stance_v03.py \
  --epochs 3 --batch-size 8 --max-length 256 --device mps
```

Uruchomienie tworzy `runs/scifact_stance_v03_YYYYMMDD_HHMMSS/` z:

- `best_model/` — checkpoint wybrany tylko przez F1 na walidacji;
- `splits.json` — identyfikatory twierdzeń (train ~65%, validation ~15%, test ~20%);
- `summary.json` — loss, wyniki bazowe, walidacyjne i finalny jednorazowy test na wewnętrznym holdoucie;
- `internal_test.csv` — przypadki pomyłek kierunku dowodu.

**Ważne:** test na odłożonych przykładach wykonywany jest **raz**, po zakończeniu selekcji checkpointu. Podział jest według ID twierdzenia, więc fragmenty tego samego twierdzenia nie mieszają się między częściami. To nadal jest test wewnętrzny z tej samej dystrybucji SciFact, a nie niezależny zewnętrzny benchmark.

Nie wykorzystujemy `claims_dev.jsonl` do trenowania, wyboru epoki ani progów. Trening korzysta z NLI MiniLM i zachowuje oryginalną kolejność wyjść `contradiction=0, entailment=1, neutral=2`. Loss liczy się tylko na logitach klas REFUTE/SUPPORT; model nie uczy się tu wykrywania braku dowodu. Przy wielozdaniowych adnotacjach zdania dowodu trafiają do jednego przykładu we właściwej kolejności.

## 3. Zmierz tylko wpływ nowego klasyfikatora na zamrożonym Top-5

```bash
RUN_DIR="$(ls -dt runs/scifact_stance_v03_* | head -1)"

python benchmarks/evaluate_scifact_stance_e2e_v03.py \
  --per-doc runs/scifact_e2e_20261122_154716/per_doc.csv \
  --model "$RUN_DIR/best_model" \
  --device mps --batch-size 8 --max-length 256 \
  --confidence-threshold 0.80
```

Wynik `runs/scifact_stance_e2e_v03_.../`:

- `summary.json`: te same metryki dla `baseline`, `new_forced`, `new_abstain`;
- `per_doc.csv`: przewidywania i wyniki nowego modelu dla **tych samych** publikacji i wybranych fragmentów.

Decyzje:

- `baseline`: dotychczasowe `pred_two_stage` z pliku Top-5.
- `new_forced`: dotychczasowy detektor (próg 0.5) + nowy dwu-klasowy stance.
- `new_abstain`: ten sam pipeline, ale jeśli detektor wskazuje dowód, a największy wynik warunkowego stance jest niższy niż **0.80**, odpowiedź to `UNCERTAIN`.

Próg 0.80 ustalony **z góry** w tym pakiecie, a nie wybrany na podstawie metryk SciFact `dev`. Wyniki modeli nie są skalibrowanym prawdopodobieństwem prawdziwości. W przypadku wyniku detektora poniżej 0.5 zwracamy etykietę operacyjną `INSUFFICIENT_EVIDENCE` — **nie** oznacza to braku dowodów naukowych globalnie.

Skrypt raportuje Precision SUPPORT tylko dla par z adnotacjami; pozostałe rekordy `UNJUDGED` nie są automatycznie negatywne. Raportuje także recall REFUTE, REFUTE→SUPPORT, udział `UNCERTAIN`, oraz sukces wśród twierdzeń z oznaczonym dowodem. Nie należy dobierać parametrów na podstawie tego wielokrotnie analizowanego zbioru `dev`.

## 4. Interpretacja

Po eksperymencie porównaj przede wszystkim **liczbę REFUTE→SUPPORT**, recall REFUTE, precyzję SUPPORT na ocenionych parach, pokrycie rozstrzygnięć i łączną liczbę prawidłowych dowodów wśród twierdzeń.

Jeśli model jest wyraźnie gorszy, należy go odrzucić, a nie dostrajać progi na `dev`. Jeśli poprawa jest przekonująca, następne zadanie to *zewnętrzny benchmark z nowymi adnotacjami*, w tym przegląd przypadków `UNJUDGED`.

**Status:** pakiet przeszedł testy jednostkowe i smoke test przygotowania danych na przykładach syntetycznych. Nie zawiera gotowych wag, a pełny trening na Twoim Macu nie był uruchamiany w środowisku autora.
