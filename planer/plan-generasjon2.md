# Plan for testen av generasjon 2

Skrevet 24. desember 2026, før noen av nettene var ferdig trent. Planen endres ikke etter at resultatene kommer.

**Spørsmål:** Blir nettet bedre mot Stockfish 19 av å lære av sine egne partier enn av like mange vanlige stillinger?

**Nett:** `gen2.pt` (egne partier) og `kontroll2.pt` (vanlige stillinger). Begge starter fra `nett_v3.pt` og trenes like mange steg.

**Kamper:** 1 000 partier per nett. Nettet får alltid 100 stillinger per trekk.

- Åpning 1 til 250: Stockfish 19 får 100 stillinger.
- Åpning 251 til 500: Stockfish 19 får 500 stillinger, der vi venter at det er omtrent jevnt.

Begge nettene spiller de samme åpningene med begge farger. Åpningene er nye (`aapninger_gen2.txt`).

**Hovedmål:** Forskjellen i poengprosent over alle 1 000 partier, regnet åpning for åpning.

- Hele usikkerhetsområdet (95 %) over null: generasjon 2 er bedre.
- Hele området under null: kontrollen er bedre.
- Null er med i området: vi har ikke vist noen forskjell.

Alle 1 000 partiene spilles før vi trekker en konklusjon, uansett hvordan det ligger an underveis.

**Hva vi kan oppdage:** Forskjeller på rundt 35 Elo eller mer. Mindre forskjeller drukner i tilfeldigheter.

**Forventning:** Liten forskjell. Nettet velger allerede samme trekk som fasiten i 45 % av stillingene fra egne partier, mot 43 % i vanlige stillinger. Det bommer litt mer når det skal vurdere hvem som står best (0,047 mot 0,037), så det er mest å hente der.
