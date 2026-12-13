# agents/: sesje z agentami kodującymi

Zgodnie z regulaminem projektu tu trafiają prompty i zapisy sesji z agentami (Claude Code), z których powstał kod
i teksty w repozytorium. Jeden plik to jedna sesja: `osobaN_RRRR-MM-DD_temat.md`.

| Plik | Osoba | Zakres |
|---|---|---|
| [osoba2_2026-11-14_detektory_xai.md](osoba2_2026-11-14_detektory_xai.md) | 2 | Detektory D0–D2, notebook `experiments.ipynb` (kroki 3–6, 10), mapy atrybucji, test masy, interwencje, fork SONICS |
| [osoba2_2026-12-13_a1_poprawki.md](osoba2_2026-12-13_a1_poprawki.md) | 2 | Przegląd gałęzi i poprawki A1: kontrola kodeka (D1 i D3 na fake'ach po kodeku YouTube), różnica różnic dla notcha, rozdzielczość D1, D3 (ResNet18), DeepLIFT, wspólna siatka, testy, kod z notebooka do `x5/`, sekcje artykułu |

## Format zapisu

- Wiadomości osoby są pokazane w całości. Odpowiedzi agenta są zwinięte (`<details>`). Przy odpowiedziach jest lista
  wywołań narzędzi z krótkim opisem, bez wyników.
- Bloki „Kompresja kontekstu” to automatyczne streszczenia, które agent tworzył przy długiej rozmowie.
- Ścieżki lokalne są zamaskowane (`<projekt>`, `~`, `<scratchpad>`, `<Drive>`), adresy e-mail usunięte. Przed dodaniem
  plik jest przeszukiwany pod kątem kluczy, tokenów i danych osobowych.
- Kod i liczby w repozytorium mają pierwszeństwo przed zapisem sesji: sesja pokazuje, jak powstały, a nie ich
  ostateczną postać.
