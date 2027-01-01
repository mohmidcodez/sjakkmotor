# Tillegg til planen for generasjon 3

Skrevet 26. desember 2026 kl. 03:20, før nettene var ferdig trent. Selve planen (`plan-generasjon3.md`) er ikke endret.

- **Trening:** Kjørt på en vanlig prosessor med fire kjerner i stedet for GPU i Colab. Antall steg, buntstørrelse, læringsrate, andel nye stillinger og startnett er som i `generasjon3.ipynb`. Begge nettene trenes samtidig på samme maskin, med to kjerner hver.
- **Store feil uten partier:** Måles med `feil_uten_sok.py` på 10 000 tilfeldige stillinger fra de siste 2 % av alle datafilene, som aldri er brukt i trening. En stor feil koster minst 0,10 i forventet poeng, slik planen sier. Stockfish 19 vurderer med 20 000 stillinger. Nettene sammenlignes på de samme stillingene.
- **Partiene:** Som i planen.
