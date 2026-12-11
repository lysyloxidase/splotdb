### Co zaznaczać w fazie A (na ślepo)
- Zaznacz każdą jawną statystykę zapisaną w abstrakcie, także jeśli dotyczy innego badania. Kontekst (np. tło, inne badanie) opisuje rola, a nie decyzja, czy zaznaczać.
- **Wartość p**: `p = 0.002`, `P < .001`, `p values <10-7`.
- **Przedział**: CI lub CrI z obiema granicami: `95% CI 0.12-0.63`, `95% credible interval, 0.77-1.24`. Przedziału bez etykiety CI (np. `0·32 [0·14-0·73]`) nie zaznaczaj jako przedziału.
- **Efekt**: estymator porównania z wartością: HR, OR, RR, IRR, DRR, mean ratio, różnica średnich (także LS), różnica proporcji, delta Cliffa, d Cohena, **win ratio, win odds, net benefit**. Również OR/HR z badań obserwacyjnych i genetycznych.
- **Efekt** to także względna różnica wobec kontroli wyrażona w %: w `slower declines in ALSFRS-R score by 36% … compared with placebo` zaznacz `declines in ALSFRS-R score by 36%`, czyli od rzeczownika wyniku do wartości z %, bez przymiotników (`slower`) i bez `compared with placebo`.
- **Asocjacja**: współczynniki korelacji (r, rs, ρ) i AUC/ROC-AUC, także AUC modeli predykcyjnych.
- **Liczebność**: liczba osób lub zwierząt: całość badania, ramiona, skryning, wykluczeni, ukończyli, zdarzenia (`58 (84%) patients` z AE), `n = 24`, `45 of 78 patients`, liczebniki słowne (`Seventy subjects`).

### Czego nie zaznaczać
- Wieku, dawek, czasów trwania, dat, stężeń i wartości laboratoryjnych.
- Średnich i odsetków w pojedynczej grupie (np. `-6.98 with tofersen`, `42.0%`), chyba że są częścią przedziału. Dotyczy to także `win probability was 0.44 … and 0.49` podanego osobno dla każdego ramienia.
- SE i SD (np. `(0.53;` po efekcie, `[10.9]` po wieku) oraz odsetków obok liczebności (`(84%)`).
- Progów i definicji (`DRR <1`, `OR >1`), liczby wariantów, genów, ośrodków i badań.

### Granice zaznaczenia
- Najkrótszy fragment z etykietą i liczbą: `HR 0.28`, `hazard ratio, 0.48`, `p = 0.002`, `43 patients`.
- Jednostkę dołącz, jeśli stoi bezpośrednio po wartości: `difference, 1.2 points`, `95% CI, 0.15-4.76 kg`.
- Estymator, przedział i p zaznaczaj **osobno**, nawet gdy stoją w jednym nawiasie.
- `45 of 78 patients` i `95/108 participants` zaznacz jako jedną liczebność.
- Liczebność bez rzeczownika zaznacz razem z orzeczeniem: `69 were randomized`, `207 were screen failures`.
- Liczby kobiet i mężczyzn zaznaczaj zawsze (rola DEMOGRAPHIC_SUBSET), także w nawiasie z wiekiem: `309 male`.
- Gdy etykieta jest oddzielona od wartości opisem wyniku, zaznacz od rzeczownika estymatora do wartości, bez `mean`, `group` i `(SE)`. Przykład: z `The mean (SE) group difference in the ALSFRS-R score from baseline to week 24 was -1.1` zaznacz `difference in the ALSFRS-R score from baseline to week 24 was -1.1`. Reguła 80 znaków tu nie obowiązuje.
- Kwalifikatory nie wchodzą do zaznaczenia: z `minimal p value=0.087` zaznacz `p value=0.087` jako wartość p.
- Zaznaczenie dłuższe niż ok. 80 znaków zwykle obejmuje kilka statystyk, więc rozbij je.

### Rodzaje narzędzia a rodzaje codebooka
- Strona pokazuje przy każdej ekstrakcji grupę codebooka i, mniejszą czcionką, nazwę rodzaju narzędzia: `P_VALUE` → p; `CONFIDENCE_INTERVAL`, `CREDIBLE_INTERVAL` → Przedział; `EFFECT_ESTIMATE` → Efekt; `ASSOCIATION_ESTIMATE` → Asocjacja; `SAMPLE_SIZE_MENTION`, `ANIMAL_COUNT`, `NON_PARTICIPANT_COUNT` → Liczebność.
- Zły rodzaj oceniaj na poziomie grupy. Przedział CI opisany jako CrI (lub odwrotnie) opisz w uwagach, ale to nie jest Zły rodzaj.

### Ocena ekstrakcji (faza B i zadanie precyzji)
- **Poprawne**: narzędzie wskazało właściwy fragment, odczytane liczby (`value`, `lower`, `upper`, `count`, operator, jednostka) zgadzają się z tekstem, a rodzaj zgadza się z tym codebookiem.
- **Zła wartość/zakres**: fragment ucięty lub za szeroki albo liczby odczytane błędnie.
- **Zły rodzaj**: np. AUC jako efekt albo liczebność jako p.
- **To nie statystyka**: według reguł powyżej tego się nie zaznacza.
- **Nie wiem**: używaj oszczędnie i opisz przypadek w uwagach.
- Werdykt nie zależy od podpowiedzi roli ani od flag i notatek narzędzia. Rolę wpisujesz osobno.
- `unit=UNSPECIFIED` jest poprawne, gdy w tekście nie ma rzeczownika (`n= 12`).
- Jeśli abstrakt nie ma żadnych statystyk, potwierdź to przy odsłonięciu. Potwierdzenie trafia do eksportu.

### Rola liczebności
- **ENROLLED_OR_TOTAL**: cała próba tego badania (włączeni, zrandomizowani, cała kohorta przypadków i kontroli).
- **ARM_OR_CONTROL_GROUP**: jedno ramię, dawka, placebo albo grupa kontrolna.
- **SCREENED**, **EXCLUDED_OR_WITHDRAWN**, **COMPLETED_OR_ANALYZED** (ukończyli, populacja analizy, przejście do OLE).
- **EVENT_OR_OUTCOME**: osoby ze zdarzeniem (AE, zgon, odpowiedź). **SUBGROUP**: podzbiór według cechy. **DEMOGRAPHIC_SUBSET**: kobiety i mężczyźni.
- **PLANNED**: liczba z protokołu lub docelowa. **OTHER_STUDY_OR_BACKGROUND**: liczba z innego badania lub bazy. Ma pierwszeństwo: ramiona cytowanego badania to OTHER_STUDY_OR_BACKGROUND, niezależnie od typu publikacji.
- `207 were screen failures` to EXCLUDED_OR_WITHDRAWN. SCREENED dotyczy tylko liczby skryningowanych (`696 participants screened`). Populacja analizy okresowej lub częściowej (`interim analysis … included 256 participants`) to COMPLETED_OR_ANALYZED.
- **PROPORTION_DENOMINATOR**: Y w `X of Y`. **ANIMAL**, **NOT_A_COUNT**, **UNCLEAR**.

### Zaznaczanie z klawiatury lub dotykiem
- Klawiatura: wejdź Tabem w tekst sekcji, ustaw kursor strzałkami, zaznacz Shift+strzałkami, potem naciśnij „Oznacz zaznaczony fragment”. Tekstu nie da się zmienić.
- Dotyk: przytrzymaj, przeciągnij uchwyty zaznaczenia, potem użyj tego samego przycisku.
