# SplotDB Clinical Evidence v0.1

Lokalne, **niewalidowane** wzbogacenie wyników PubMed o typ publikacji i ograniczenia interpretacji. Wykorzystuje metadane `publication_types` zapisane już przez importer v0.1. Jeśli brak szczegółowych metadanych, stosuje proste reguły z tytułu/abstraktu, oznaczone `TITLE_ABSTRACT_HEURISTIC`. To nie jest ocena GRADE, ocena ryzyka biasu, walidacja wyniku klinicznego ani rozstrzyganie prawdziwości tezy.

## 1. Instalacja

```bash
cd ~/Desktop/splotdb_project
unzip -o ~/Downloads/splotdb_clinical_evidence_v01.zip -d .
python -m unittest discover -s tests -p 'test_splotdb_clinical_evidence_v01.py' -v
```

## 2. Audyt metadanych całego lokalnego korpusu — bez modeli

```bash
python tools/splotdb_clinical_evidence_v01.py \
  --papers data/pubmed_pilot/papers.jsonl \
  --output runs/pubmed_clinical_audit_v01
```

Sprawdź `runs/pubmed_clinical_audit_v01/summary.json` i `publication_designs.csv`. Jeśli katalog istnieje, użyj nowej nazwy output zamiast nadpisywania wyników.

## 3. Lokalna wersja Live Evidence z typem publikacji

```bash
python tools/splotdb_live_clinical_v01.py --prepare-only
python tools/splotdb_live_clinical_v01.py --serve --device mps
```

Otwórz **http://127.0.0.1:8767**. Pozostaw dotychczasowy interfejs `8766` bez zmian. Albo wykonaj pojedyncze zapytanie z terminala:

```bash
python tools/splotdb_live_clinical_v01.py \
  --claim 'Restoring mitochondrial function has been proven to cure amyotrophic lateral sclerosis in humans.' \
  --device mps
```

## Co jest dodane do odpowiedzi?

Dla każdego dokumentu: `clinical_evidence.design`, `design_basis`, `publication_types_source`, `flags`, `claim_scope`, `clinical_effect_status=NOT_ASSESSED`. Stan referencyjny niezmiennie `NOT_ANNOTATED`; stare predykcje modelu nie są nadpisywane. Źródło SQLite jest otwierane przez dotychczasowy Live PubMed jako tymczasowy snapshot. Nie modyfikujemy indeksu ani modeli.

**Ograniczenia:** kategorie pochodzące z tekstu są heurystykami. Typ `Review` nie dowodzi jakości przeglądu ani niezależności cytowanych badań. Typ `Clinical Trial` nie gwarantuje prawidłowej randomizacji, braku biasu, istotności wyniku ani wyleczenia. Samo pojawienie się słowa `cure` nie jest dowodem. W przypadku ocen klinicznych wymagane są jawne punkty końcowe, porównanie grup, populacja, metodyka i kontrola źródła/full-text. Wyniki mogą się zdezaktualizować po wycofaniu/korekcie publikacji.

**Bezpieczeństwo:** API działa lokalnie na `127.0.0.1`. Nie wystawiaj serwera publicznie; nie wykorzystuj predykcji do decyzji klinicznych. Zawiera ten sam nieskalibrowany checkpoint co wcześniejszy pilot. Powodzenie testów jednostkowych nie oznacza sprawdzenia całej inferencji na Macu.
