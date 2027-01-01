# Plan for testen av generasjon 3

Skrevet 25. desember 2026, før nettene er trent. Planen endres ikke etter at resultatene kommer.

**Bakgrunn:** Generasjon 2 trente på alle stillingene fra egne partier og ble ikke målbart bedre enn kontrollen. Nettet gjorde en stor feil i bare en liten del av dem.

**Spørsmål:** Blir nettet bedre av å trene ekstra på stillingene der det selv gjør en stor feil?

**Nett:** Begge starter fra `gen2.pt` og trenes 4 000 steg. I hver bunt er 1 av 16 stillinger nye, resten er de samme gamle som før.

- `gen3.pt` får stillinger der `gen2.pt` gjør en stor feil uten søk. En stor feil koster minst 0,10 i forventet poeng, og er bekreftet med et søk på 5 000 stillinger.
- `kontroll3.pt` får like mange tilfeldige stillinger fra samme sted, med like grundig fasit.

**Først, uten partier:** Hvor ofte gjør hvert nett en stor feil i stillinger som er holdt utenfor all trening? Dette viser om nettet har lært noe generelt eller bare pugget.

**Hovedmål:** Som for generasjon 2. 1 000 partier per nett med 100 stillinger per trekk, mot Stockfish 19 med 100 stillinger (åpning 1 til 250) og 500 stillinger (åpning 251 til 500). Åpningene er nye (`aapninger_gen3.txt`). Vi ser på forskjellen i poengprosent over alle partiene, regnet åpning for åpning.

- Hele usikkerhetsområdet (95 %) over null: generasjon 3 er bedre enn kontrollen.
- Null er med i området: vi har ikke vist noen forskjell.

Alle partiene spilles før vi trekker en konklusjon.

**Når vi stopper:** Slår ikke generasjon 3 kontrollen, stopper vi med generasjoner for et nett av denne størrelsen, og skriver det som resultat.

**Forventning:** Færre store feil i stillinger som er holdt utenfor, men liten forskjell i partier. Med søk oppdager nettet allerede en del av feilene selv.
