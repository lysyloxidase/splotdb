# SplotDB HealthVer Gold Provenance Audit v0.1

Ten eksperyment **nie trenuje modeli, nie dobiera progu i nie zastępuje oryginalnych etykiet benchmarku**. Weryfikuje pochodzenie 903 etykiet z HealthVer/MultiVerS i pokazuje diagnostykę osobno dla 599 dokumentów z jawną adnotacją SUPPORT/REFUTE oraz 304 cytowanych dokumentów bez adnotacji (w źródłowym benchmarku: NEI).

Źródła protokołu:
- [Oficjalny builder HF — HealthVer/MultiVerS](https://huggingface.co/datasets/dwadden/healthver_entailment/blob/main/healthver_entailment.py), `verdict = "NEI"` gdy brak `evidence` dla cytowanego dokumentu.
- [MultiVerS (Wadden et al., NAACL 2022)](https://aclanthology.org/2022.findings-naacl.6/).
- [HealthVer (Sarrouti et al., EMNLP 2021)](https://aclanthology.org/2021.findings-emnlp.297/).

Wynik poprzedniego testu jest **poprawnym wynikiem względem oryginalnego protokołu benchmarku**. Jednocześnie `CITED_NO_EVIDENCE_ANNOTATION` należy przechowywać jako atrybut pochodzenia i nie interpretować jako niezależnie zweryfikowanego braku dowodu w świecie. Zebrane opinie jednego recenzenta AI nie zastępują oryginalnego gold ani oceny eksperckiej.

## Instalacja (Mac, istniejący projekt)

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_healthver_provenance_v01.zip -d .
python -m unittest discover -s tests -p 'test_healthver_provenance_audit.py' -v
```

## Audyt źródła + wyników (bez nowych predykcji)

```bash
python benchmarks/healthver_provenance_audit.py \
  --per-pair runs/healthver_independent_20261122_171501/per_pair.csv \
  --archive data/healthver_independent/data.tar.gz \
  --review data/healthver_manual_labels_reviewer_AI.csv \
  --output runs/healthver_provenance_audit_v01
```

Ten skrypt czyta `claims_test.jsonl` **bezpośrednio z tarballa**, identyfikuje źródło etykiet, a następnie porównuje wszystkie identyfikatory par i etykiety z zapisanymi przewidywaniami. Jeżeli podana ścieżka do tarballa nie istnieje, skrypt oznacza `source_verification=NO_INFERRED_FROM_BENCHMARK_PARSER` i wyświetla ostrzeżenie; taki wynik nie jest równoważny niezależnej weryfikacji. Gdy brakuje pliku `data.tar.gz`, można ponownie wykonać wcześniejszy `python benchmarks/benchmark_healthver_independent.py --prepare-only` (pobranie danych, bez inferencji modeli).

Powstaną:
- `summary.json`: trzy rozdzielne grupy ewaluacyjne (903, 599, 304) i przedziały bootstrap liczone po *twierdzeniach*, nie po parach.
- `pair_label_provenance.csv`: oryginalna etykieta, jej źródło, wynik weryfikacji względem upstream oraz predykcje modeli.
- `manual_adjudication_queue.csv`: 60 wstępnych, **nieeksperckich** ocen AI, zachowanych obok, a nie zamiast oryginalnej etykiety.

## Interpretacja

1. **903 pary:** odtwarza pierwotny benchmark MultiVerS/HealthVer; NEI to oficjalna etykieta operacyjna dla cytowanego dokumentu bez jawnej adnotacji.
2. **599 par z jawnie oznaczonym dowodem:** pozwala ocenić, jak często detektor odrzuca źródłowo oznaczone dowody oraz jak model odróżnia SUPPORT od REFUTE. Liczenie Accuracy na tej grupie nadal karze predykcję `NEI`, ponieważ źródło uznaje te dokumenty za dowodowe.
3. **304 pary z cytowanymi, nieoznaczonymi dokumentami:** zachowują oryginalną etykietę NEI w benchmarku, ale ich rzeczywista wystarczalność dowodowa wymaga kontroli. Nie traktuj przewidywań SUPPORT jako udowodnionych błędów medycznych.
4. **Próbka 60:** niereprezentatywna, świadomie dobrana do diagnostyki. Wymaga drugiego niezależnego recenzenta i dostępu do pierwotnych fragmentów źródłowych.

**Uwaga:** HealthVer `test` i jego etykiety były już wielokrotnie analizowane. Nie trenuj ani nie optymalizuj progów na tym zbiorze i nie przedstawiaj kolejnego testu na nim jako nowej niezależnej walidacji.
