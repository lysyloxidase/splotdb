# SplotDB Evidence View v0.1 — prezentacja dowodów

To **lokalny audytowy podgląd** 903 par HealthVer z ewaluacji v0.3. Nie zmienia bazy SQLite, nie uczy modeli i nie wymaga serwera ani nowych bibliotek Python. Nie jest jeszcze integracją z UI produkcyjnym ani schematem SplotDB.

## Instalacja w `~/Desktop/splotdb_project`

```bash
unzip -o ~/Downloads/splotdb_evidence_view_v01.zip -d .
python -m unittest discover -s tests -p 'test_evidence_view_v01.py' -v
```

## Generowanie

```bash
python tools/build_evidence_view_v01.py \
  --input runs/evidence_evaluation_v03/per_pair_epistemic.csv \
  --output runs/evidence_view_v01
open runs/evidence_view_v01/evidence_view.html
```

Powstają: `evidence_view.html` (samodzielny plik offline, filtrowanie, pełne abstrakty), `evidence_records.jsonl` (ustrukturyzowane, jawnie odróżnione metadane) oraz `summary.json` (liczebności, SHA-256 źródłowego CSV). Nie ma pobierania danych ani połączeń sieciowych.

## Nienaruszalne reguły semantyczne

1. `official_benchmark_label=INSUFFICIENT_EVIDENCE` u cytowanej publikacji bez adnotacji jest **operacyjną etykietą benchmarku**; `semantic_reference_label=NOT_ANNOTATED` oznacza brak znanej prawdy referencyjnej dla tej pary.
2. `predictions.*=INSUFFICIENT_EVIDENCE` to **predykcja modelu**; nie oznacza automatycznie braku dowodu w rzeczywistości.
3. `predictions.*=UNCERTAIN` oznacza **wstrzymanie decyzji**, a nie brak dowodu.
4. `EXPLICIT_EVIDENCE` odnosi się do **adnotacji HealthVer**, nie niezależnie sprawdzonej prawdziwości biologicznej.
5. `detector_score` pozostaje niekalibrowanym wynikiem diagnostycznym; **nie** jest prawdopodobieństwem poprawności.
6. `evidence_records.jsonl` jest **eksportem audytowym**. Nie należy go automatycznie importować jako potwierdzone fakty do grafu dowodów.
7. HealthVer `test` był wielokrotnie analizowany, więc ten podgląd **nie jest nowym testem niezależnym**.

Przy dużych zbiorach plik HTML może mieć wiele MB. Zawiera pełne teksty abstraktów z CSV i powinien być przechowywany lokalnie.
