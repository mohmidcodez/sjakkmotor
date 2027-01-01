# Sjakkmotor med eget nevralt nett

En sjakkmotor i Python og PyTorch. Et nevralt nett på 3,2 millioner vekter foreslår trekk og vurderer stillingen, og et trevalgsøk (PUCT, som i AlphaZero) bruker forslagene til å velge hva som undersøkes.

**Resultat:** 83 % av poengene i 500 partier mot Stockfish 19, når begge får vurdere 100 stillinger per trekk.

## Hva resultatet betyr, og ikke betyr

- Stockfish er kraftig begrenset her. Den er laget for å undersøke millioner av stillinger, ikke 100.
- Like mange stillinger er ikke like lang tid. Nettet brukte rundt 390 ms per trekk og Stockfish rundt 3 ms, målt på én kjerne hver. Med like lang tid ville Stockfish vunnet klart.
- Nettet har lært av Stockfish 16, som satte fasit på rundt 9 millioner treningsstillinger. Motstanderen er Stockfish 19.

## Resultater

Nettet får alltid 100 stillinger per trekk. Hver åpning spilles med begge farger. Elo er målt mot den begrensede motstanderen, med 95 % usikkerhet.

| Nett | Stockfish får | Partier | Seier-remis-tap | Poeng | Elo |
| --- | --- | --- | --- | --- | --- |
| Første nett, 0,6 mill. vekter | 100 | 200 | 50-27-123 | 31,8 % | −133 (−182 til −89) |
| Større nett, 3,2 mill. vekter | 100 | 200 | 150-23-27 | 80,8 % | +249 (198 til 311) |
| `gen2.pt` | 100 | 500 | 381-68-51 | 83,0 % | +275 (243 til 312) |
| `gen2.pt` | 500 | 500 | 201-76-223 | 47,8 % | −15 (−42 til 11) |

Det er altså omtrent jevnt når Stockfish får fem ganger så mange stillinger.

## To forsøk som ikke ga målbar bedring

Begge forsøkene ble planlagt skriftlig før resultatene kom ([planer](planer)). Hvert nett spilte 1 000 partier, og ble sammenlignet med et kontrollnett som fikk like mye trening på vanlige stillinger.

| Spørsmål | Forskjell fra kontrollen | Konklusjon |
| --- | --- | --- |
| Hjelper det å lære av egne partier? (generasjon 2) | +2,1 prosentpoeng (−1,2 til 5,4) | Ikke vist |
| Hjelper det å trene på egne feil? (generasjon 3) | +2,1 prosentpoeng (−1,3 til 5,5) | Ikke vist |

Generasjon 3 husket mest svarene. Den feilet i 40 % av feilstillingene den hadde trent på, men i 60 % av like stillinger den ikke hadde sett. Kontrollen feilet i 63 % av begge.

Testen kan med rimelig sikkerhet oppdage forskjeller på rundt 5 prosentpoeng. Mindre forbedringer kan finnes uten at den ser dem.

## Kjør det selv

Du trenger Python og [Node.js](https://nodejs.org).

```
pip install -r requirements.txt
npm pack stockfish@19.0.2
tar xzf stockfish-19.0.2.tgz
export SF19="$PWD/package/bin/stockfish-19-single.js"
python kamp.py gen2.pt 4 100 --ut min_kamp.pgn
```

I PowerShell skriver du `$env:SF19 = "$PWD\package\bin\stockfish-19-single.js"` i stedet for linjen med `export`.

Den siste linjen spiller fire partier. Resultatet skrives ut, og partiene lagres i `min_kamp.pgn`.

Regn ut sammenligningene på nytt fra partiene:

```
python sammenlign.py partier/kamp_gen2.pgn partier/kamp_kontroll2.pgn
python sammenlign.py partier/kamp_gen3.pgn partier/kamp_kontroll3.pgn
```

## Filer

| Fil | Hva den gjør |
| --- | --- |
| `nett.py` | Koder brettet og definerer nettet |
| `sok.py` | Trevalgsøket |
| `rask.py` | Kjører nettet raskere på CPU med ONNX Runtime |
| `uci.py` | Snakker med Stockfish |
| `kamp.py` | Spiller kamper og regner ut usikkerheten |
| `lag_data.py`, `lag_generasjon.py` | Lager treningsstillinger med fasit fra Stockfish |
| `tren.py` | Trener nettet. Kan pauses og fortsettes |
| `finn_feil.py` | Finner stillinger der nettet gjør en stor feil |
| `feil_uten_sok.py`, `laert_eller_pugget.py` | Måler hvor gode trekkene er uten søk, og om nettet lærte eller husket |
| `lag_testaapninger.py`, `spill_plan.py`, `sammenlign.py` | Lager åpninger, spiller testene og sammenligner to nett |
| `gen2.pt`, `gen3.pt` | Ferdig trente nett |
| `partier/` | Alle partiene i tabellene, pluss noen ekstra kamper |
| `planer/` | Planene som ble skrevet før testene |

Treningsstillingene og de andre nettene er ikke med, fordi de tar mye plass. `lag_data.py` lager nye stillinger og trenger Stockfish 16. Oppgi hvor den ligger med `SF16`.
