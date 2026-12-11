# SplotDB Reliability & Evidence Evaluation v0.1

Cel: przetestować, jak ostrożniejsze, **z góry ustalone** reguły decyzji zmieniają ryzyko fałszywego SUPPORT i odsetek wstrzymanych rozstrzygnięć. Bez ponownego uruchamiania modeli, treningu, zmieniania oryginalnych wyników i zapisu do SQLite.

## Instalacja

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_reliability_v01.zip -d .
python -m unittest discover -s tests -p 'test_scifact_reliability.py' -v
```

## Uruchomienie na Twoim eksperymencie Top-5

```bash
python benchmarks/scifact_reliability_audit.py \
  --per-doc runs/scifact_e2e_20261122_154716/per_doc.csv \
  --per-claim runs/scifact_e2e_20261122_154716/per_claim.csv
```

Skrypt zapisze nowy katalog `runs/scifact_reliability_...` z:

- `summary.json` — wyniki wszystkich z góry zdefiniowanych polityk.
- `risk_coverage.csv` — porównanie ryzyka fałszywego SUPPORT, pokrycia, recall REFUTE oraz liczby `UNCERTAIN`.
- `per_doc_policy_comparison.csv` — predykcje dla wszystkich 1500 par.
- `manual_review_queue.csv` — P0: REFUTE błędnie SUPPORT, P1: brak adnotowanego dowodu błędnie SUPPORT, P2: nieocenione publikacje z SUPPORT, P3: pominięte SUPPORT. Kolumny do ręcznej adnotacji są puste.

## Definicje i ograniczenia

`baseline`: oryginalne zachowanie systemu, bez `UNCERTAIN`.

`cautious` i `strict`: dwie **heurystyczne**, ustalone wcześniej polityki. Zwrot `UNCERTAIN` to jawne wstrzymanie się od rozstrzygnięcia, nie jest synonimem `INSUFFICIENT_EVIDENCE`. Warunki obejmują próg detektora oraz warunek relacji SUPPORT/REFUTE, liczony na podstawie obu niekalibrowanych wyników modelu stance.

**UWAGA:** liczby wyrażone jako p_* nie są zweryfikowanym prawdopodobieństwem prawdziwości. Zaostrzenie progu może zwiększyć precyzję kosztem recall i liczby wstrzymanych decyzji. Nie wolno wybierać najlepszych progów na podstawie przedstawionych wyników `dev` i traktować tego jako walidacji.

Na SciFact `dev` nie ma kompletnych etykiet dla większości publikacji zwróconych przez retriever. `UNJUDGED` nie jest etykietą negatywną. Wyniki na parach z adnotacjami nie są gwarancją jakości na pozostałych parach. Model klasyfikuje relację twierdzenie–konkretny abstrakt, nie rozstrzyga prawdziwości twierdzenia globalnie.

**Co dalej:** ręcznie ocenić (z oryginalnymi abstraktami) reprezentatywną, losową próbę publikacji `UNJUDGED`, a także wszystkie błędy P0. Następnie zamrozić politykę i przeprowadzić niezależną ewaluację na nieużywanym dotychczas zbiorze. Nie tworzyć zweryfikowanych relacji grafowych bez ludzkiej weryfikacji.

## Gotowe wyniki

W ZIP znajdują się także raporty utworzone z Twojego wcześniejszego przebiegu Top-5: `reports/scifact_top5_reliability/`. Te dane można analizować od razu, bez ponownego uruchamiania eksperymentu na Macu. Na 280 ocenionych parach polityki baseline/cautious/strict dają odpowiednio 30/11/5 błędnych SUPPORT; jednocześnie łączny sukces na 188 twierdzeniach spada 122/103/89. **Nie wolno wybierać jednej z polityk na podstawie tych wyników jako finalnie zwalidowanej**.
