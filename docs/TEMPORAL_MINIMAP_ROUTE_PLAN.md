# Temporal minimap route-veto: rozhodnutí a plán

> Historical route-hint plan. The selector branch did not produce a measurable
> directional repair and is not the current controller work. Its safe insight
> remains: minimap state is a high-level intent cue, never a direct steering
> command. The current foundation-policy plan is
> [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

## Architektonická změna po human auditu

Frame-level route steering veto je nahrazeno směrem **vision-first,
route-conditioned maneuver selection**. Minimap modul nesmí blokovat malé
opačné korekce řízení. Vydává pouze řídký high-level hint:

- `seek_left`: hledej další vizuálně průjezdnou větev vlevo;
- `keep_road`: drž se současné silnice včetně jejích lokálních oblouků;
- `seek_right`: hledej další vizuálně průjezdnou větev vpravo;
- `arrived`, `turnaround`, nebo `uncertain`.

Vision zůstává autoritou pro průjezdný prostor, vedení v pruhu, překážky a
okamžitý steering. Route hint pouze aktivuje hledání manévru; odbočení se smí
zahájit až po vizuálním potvrzení skutečné větve. Budoucí A/D onsety nejsou
autoritativní ground truth, protože míchají navigační manévry, lane corrections
a recovery.

Nový 500-case dataset potvrzuje train-only grouped signál pro `keep_road`
(F1 `0.893`) a `seek_left` (`0.846`). `seek_right` zatím není použitelný
(`0.271`, pouze 20 pozitivních případů). Report:
`artifacts/audits/v6-temporal-minimap-route/VISION_FIRST_ROUTE_HINT_HUMAN_500.md`.

Po cíleném 300-case right batchu máme 800 unikátních direct route-hint labelů.
`seek_right` vzrostl z 20 na 57 případů, ale top-1 minimap ridge má stále
grouped F1 jen `0.296`; při thresholdu `0.9` má pravý hint recall `0.105`.
Další stejné ridge-enriched right labelování proto není prioritou. Další
experiment musí porovnat vision-only a vision-plus-route-prior reprezentaci:
vision má určit průjezdnou větev, minimapa pouze dodat konzervativní hint.
Report: `artifacts/audits/v6-temporal-minimap-route/VISION_FIRST_ROUTE_HINT_HUMAN_800.md`.

První screen probe potvrdil rozdělení rolí: zamaskovaný screen neumí z
jednoho framu spolehlivě předpovědět navigační intent (frozen ImageNet
screen-only macro-F1 `0.358`; screen+ridges `0.500`; ridge-only reference
`0.670`). To není STOP pro vision-first architekturu, ale STOP pro špatný
screen→route-intent target. Další dataset musí anotovat pouze vizuálně
průjezdné větve (`left / forward / right / complex / blocked`), bez minimapy;
route hint pak bude tyto branch candidates pouze vybírat. Report:
`artifacts/audits/v6-temporal-minimap-route/VISION_FIRST_SCREEN_PROBE.md`.

## Původní rozhodnutí a experimentální historie

Nový směr projektu je **temporal minimap route-veto**. Cílem není nahradit
řízení z obrazu ani vytvořit minimap-only autopilota. Modul z aktivní cyan
navigační trasy pouze s vysokou jistotou potlačí steering opačným směrem.

Například: pokud vision controller navrhuje `left`, ale route modul několik
po sobě jdoucích snímků s vysokou jistotou indikuje blížící se pravý oblouk,
gate může návrh `left` změnit na neutrál. Nejasný route výstup nikdy
negeneruje steering. Brzda a couvání jsou mimo tento modul.

## Proč tato reprezentace

Hrubé statistiky cyan pixelů jsou jen levný test signálu. Cílovou
reprezentací je anchor-rooted, **top-K uspořádaná cesta** z měkké cyan mapy:

```text
minimap crop
  -> soft cyan likelihood (jemná mapa)
  -> několik seedů poblíž zamčeného anchoru
  -> 2--3 hladké kandidátní cesty od anchoru
  -> vyhlazené polyline + křivost + kvalita + nejednoznačnost
  -> pouze kauzální historie 0.7 / 2 / 5 s
  -> P(left), P(right), P(uncertain)
  -> hysteretické veto opačného steeringu
```

To zachová pořadí „nejdřív rovně, potom doprava“ a dovolí měřit vzdálenost k
ohybům. Nevnucuje přitom jednu orientaci: pokud route geometrie nedokáže
spolehlivě rozlišit budoucí a minulou větev, výstup je `uncertain`.

## Pevné kontrakty

- Do route vstupu nesmí přijít raw historie akcí, A/D state ani budoucí frame.
- A/D key-down eventy jsou výhradně offline budoucí label.
- Anchor, barevný filtr, crop, thresholdy a modelové parametry se vybírají jen
  na development-train route groups. Development-validation se nesmí použít
  pro jejich ladění.
- Každá časová feature je left-looking: input timestamp je nejvýše rozhodovací
  čas. Žádný centered smoothing, zpětné opravení tracku ani budoucí
  interpolace.
- V runtime při chybějící trase, větvi, zakrytí HUD nebo nízké confidence
  modul abstainuje.
- Route výstup nikdy neznamená brzdu nebo couvání. `turnaround` znamená jen
  „route je za aktuálním směrem“; není to přímý příkaz ke klávese ani k U-turnu.

## Stav k 22. 7. 2026

- Cyan route cue je dostupný téměř ve všech train/validation minimapách.
- Train-only geometrická kalibrace zafixovala pracovní anchor `(0.45, 0.51)`.
  Je to auditní hypotéza, ne důkaz přesné ikonové pozice auta.
- Existuje label contract z reálných A/D key-down eventů: první budoucí onset
  ve třídách `0--0.5`, `0.5--1.5`, `1.5--3`, `3--6 s`, nebo `none`.
- Strict pre-onset cohort vylučuje právě držené A/D a nedávný onset; je určen
  pro první anticipační audit. Operational cohort se reportuje zvlášť.
- Dřívější statický route probe ukázal signál, ale není rozhodnutím o nasazení:
  používá jiný, jednodušší label contract a neměří eventové false alarmy.
- F2/E1 top-1 ridge geometrie na 500 human anotacích dosáhla train-only
  leave-route-group-out macro-F1 `0.750` proti `0.207` pro always-straight
  baseline. `right` (`0.509`) a route `v4-route-04` (`0.597`) jsou nejslabší.
  Top-2 geometrie macro-F1 nezlepšila (`0.725`), takže druhý kandidát zůstává
  pouze hypotéza pro ambiguity, ne důvěryhodná větev.
- Kauzální F2 historie 0.7/2/5 s neprošla train-only onset gate. Při pooled
  `0.5` false intent eventu/min zvýšila recall jen z `4.1 %` na `4.7 %`, ale
  zkrátila median lead time z `1.92 s` na `1.35 s`. Route `v4-route-04` má
  recall jen `0.3 %` a route-05 samostatně překračuje false-alarm budget.
  Výsledek je stabilní přes tři minibatch seeds. Stav je **STOP/DIAGNOSE**:
  nečíst validation, nejít do F3 ani controlleru; nejdřív auditovat, které A/D
  onsety skutečně odpovídají navigační zatáčce versus lokální korekci/recovery.

Artefakty:

- `artifacts/audits/v6-temporal-minimap-route/anchor-train-only.json`
- `artifacts/audits/v6-temporal-minimap-route/onset-contract-train.json`
- `artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-features.jsonl`
- `artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-human-geometry.json`
- `artifacts/audits/v6-temporal-minimap-route/F2_RIDGE_HUMAN_GEOMETRY.md`
- `artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-train-features.jsonl`
- `artifacts/audits/v6-temporal-minimap-route/anchor-ridge-e1-temporal-onsets-train.json`
- `artifacts/audits/v6-temporal-minimap-route/F2_TEMPORAL_ONSET_TRAIN.md`

## Konkrétní plán

### F0 — informační a datový audit

1. Vytvořit online replay rozhraní: frame po framu, pouze minulý buffer,
   log každé vstupní a label timestamp hranice.
2. Zafixovat event matching a false-alarm budget před první validací:
   správný intent nastal v okně 6 s před pravým A/D onsetem; reportovat false
   intent events/min i false-intent seconds/min.
3. Připravit slepý kontakt-sheet / jednoduchý labeler pro 40--60
   stratifikovaných sekvencí minimap bez action labelu. Člověk označí pouze
   geometrii route: `left`, `right`, `straight`, `turnaround`, `ambiguous`,
   `route_missing` a stav vůči prvnímu ohybu: `far`, `approaching`,
   `at_bend`, `past_bend`. Volitelně označí frame nebo bod, kde první ohyb
   začíná. Neodhadovat budoucí A/D ani okamžik lidského pohybu.
4. Ručně ověřit, zda cyan chevrony nebo jiný marker poskytují čitelnou
   orientaci. Tento signál je pomocný, nikoliv nutný.

První review UI je `scripts/run_minimap_route_review.sh`. Ukazuje jen jednu
zvětšenou minimapu s oranžovým anchorem a přijímá jediný geometrický label:
`A` levý ohyb, `W` rovně, `D` pravý ohyb, `X` otočit se, `S` nejasné. Odpověď
se po každém stisku ihned uloží.

**STOP F0:** pokud člověk nedokáže konzistentně určit směr route a její stav
vůči prvnímu ohybu, route-only orientace není dost identifikovatelná pro
bezpečné veto. A/D onset se s lidským geometrickým labelem porovnává až
později jako samostatná otázka: nakolik lidské zatáčení skutečně následuje
navigační trasu.

### F1 — E0: levná soft-polar baseline

1. Změnit cyan detekci na soft likelihood mapu, lehce ji vyhladit a zmenšit
   na jemné rozlišení.
2. Kolem zamčeného anchoru extrahovat 6 radiálních pásem a 8--12 sektorů:
   cyan mass, dominantní úhel, koncentraci, levá/pravá asymetrie, vzdálenost
   ridge a jednoduchý proxy signed-curvature.
3. Pro každou frame feature vytvořit pouze kauzální current/EMA/slope/min/max
   přes 0.7, 2 a 5 sekund; přidat validitu a stabilitu confidence.
4. Natrénovat train-only regularizovanou logistic regression. Hranice,
   kalibraci a případný class weighting vybrat grouped CV pouze uvnitř trainu.
5. Jednou změřit development-validation na eventech, route-balanced a při
   pevných false-alarm bodech (např. 0.1/0.25/0.5 false intent events/min).

**GO F1:** při malém false-alarm budgetu musí přijaté směrové rozhodnutí být
téměř bezchybné, mít praktický lead time (cílově median alespoň 0.7 s) a
fungovat mimo jednu route group. Coverage 10--30 % je pro veto dostatečná.

**STOP/DIAGNOSE F1:** slabý E0 sám o sobě nevyvrací path směr. Nejdříve
porovnat s lidským/oracle orientačním auditem; pokud ani ten nevidí signál,
neimplementovat path extractor.

### F2 — E1: anchor-rooted polar ridge (tvůj nápad, levná verze)

1. Na 64×64 soft cyan mapě převést okolí anchoru do polárního prostoru
   `radius × angle`.
2. Dynamickým programováním/Viterbi držet 1--2 hladké ridges s penalizací
   velkého úhlového skoku a slabé cyan evidence.
3. Každý ridge resamplovat na 16 anchor-relative bodů podle arc length.
4. Uložit continuous geometrii: `sin/cos` tangent, signed turning increments,
   cumulative curvature, first-bend distance, straightness, score a
   top-1/top-2 margin.
5. Přidat stejné kauzální temporal agregáty jako E0 a porovnat se stejným
   false-alarm budgetem.

**GO F2:** E1 musí významně snížit false opposite intent nebo zvýšit event
recall/lead time proti E0. Samotný růst frame accuracy nestačí.

### F3 — E2: top-K Cartesian soft path extractor

Pouze pokud E1 selže na hairpinech, smyčkách nebo ne-monotónních tvarech a
ruční/oracle audit ukáže, že informace existuje.

1. Seed region 2--4 buněk kolem anchoru, nejvýše 4--8 seed kandidátů.
2. Beam search (šířka 8--16) přes 8/16 směrů na měkké mapě. Score kombinuje
   cyan evidence podél segmentu, plynulost tangenty/křivosti, krátké gapy,
   zákaz smyček a HUD masku.
3. Sloučit téměř totožné hypotézy, ponechat top-2/3 rozdílné cesty.
4. Nevybírat nuceně forward/back. Uložit obě orientace, score gap, branch
   ambiguity a pouze kauzální temporal consistency.
5. Vyhodnotit stejnými metrikami jako E0/E1.

### F4 — model a selective gate

1. Nejprve logistic regression, pak případně shallow GBDT nad continuous
   geometrií a temporal agregáty.
2. Pokud agregáty nestačí, až potom malý causal TCN (2--3 bloky, 32--48
   channels); žádný bidirectional RNN.
3. Kalibrovat `P(left)` a `P(right)` na train calibration fold; zmrazit jeden
   threshold.
4. Gate aktivovat až po 2--3 konzistentních predikcích, ihned rušit při
   uncertainty a limitovat životnost bez obnovy na 0.5--1.0 s.

### F5 — route-veto bez rizika

1. Offline replay celých jízd: logovat hypotetické veto, zabráněné opačné
   steeringy, potenciálně zablokované správné korekce, chatter a délku veta.
2. Live shadow mode: pouze log, žádný vstup do klávesnice.
3. Teprve po splnění metrik povolit omezené veto; nikdy přímé route steering
   ani vazbu na brzdu/couvání.

## Metriky pro každou fázi

- EventRecall@false-alarm budget samostatně pro left/right.
- Median a kvartily lead time; podíl eventů detekovaných 0.5/1.5/3 s předem.
- False intent events/min, false-intent seconds/min, P95 délka, chatter a
  opposite-intent eventy.
- Coverage, risk-coverage křivka a error pouze na accepted rozhodnutích.
- Brier score/reliability pro left/right a stabilita thresholdů.
- Micro i macro přes route groups, včetně worst-group výsledku. Nejistotu
  bootstrapovat po route groups/jízdách, nikdy po jednotlivých framech.

## Anti-leakage a sanity checks

- Assertovat `max_input_timestamp <= decision_timestamp < label_onset`.
- Porovnat s promíchanou temporal historií: zisk E1/E2 musí zmizet.
- Ablace absolute orientation, candidate history a jednotlivých cyan
  komponent/HUD zón.
- Testovat route memorization pomocí leave-route-group-out a nearest-neighbor
  retrieval feature sekvencí.
- Ručně označit reprezentativní A/D onsets jako route-following turn versus
  lokální korekce/recovery; onset není automaticky navigační zatáčka.

## Záznam: screen-only visual branch affordance (2026-07-22)

Lidský kontrakt je explicitní a nesmí se zaměňovat s nahranými klávesami:
`left_branch`/`right_branch` uživatel označuje **jen tehdy**, když je na
aktuálním zakrytém screenu jasně vidět samostatná průjezdná křižovatka nebo
větev. `follow_current` zahrnuje běžný oblouk i všechny lane corrections.
Historické A/D pulsy se použily pouze pro enrichment výběru karet; nejsou
ground truth a neznamenají, že lidské branch štítky obsahují korekce.

Uživatel označil 1 250 unikátních obrazovek se zakrytou minimapou: 1 024
`follow_current`, 101 `left_branch`, 85 `right_branch`, 3 `multiple_complex`
a 37 `uncertain`. Prvních 750 pochází ze tří V4 development route groups;
dalších 500 je rovnoměrně rozděleno přes 14 starších, obrazově kompatibilních
session. Tím přibyly skutečné větve, ale i 426 legitimních negativních
`follow_current` případů — jejich převaha je vlastností běžné jízdy, nikoli
chybou anotace.

Zmražený externí ImageNet ResNet-18 s lineární, class-balanced hlavou byl
vyhodnocen leave-one-session-or-route-group-out přes všech 17 skupin. Na
třech třídách (`follow_current`, `left_branch`, `right_branch`) dosáhl macro
F1 0.373; left F1 0.178 a right F1 0.068. Ani při prahu 0.90 nemá přijatá
levá ani pravá větev použitelnou přesnost (0.103, resp. 0.136).

**Rozhodnutí:** tento single-frame obrazový probe nesmí potvrzovat větev ani
ovlivnit řízení. Výsledek nevyvrací kvalitu lidských štítků: říká pouze, že
jediný zmenšený statický obraz s frozen generic encoderem nedostatečně
generalizuje geometrii křižovatky. Další bounded experiment je krátký
**kauzální screen-context** (např. posledních 1–2 s, minimapa stále zakrytá),
který může zachytit stabilní otevírání silnice a větví. Route hint zůstává jen
konzervativní aktivace hledání vlevo/vpravo; temporal vision musí větev
potvrdit. Report:
`artifacts/audits/v6-temporal-minimap-route/screen-branch-affordance-frozen-imagenet-all-sessions.json`.

## Aktuální stav po screen-context, paired a score auditu (2026-07-26)

Kauzální 2s probe je dokončený. Single-frame zůstal lepší než temporal
pooling/TCN; temporal-shuffle byl srovnatelný. Temporal vision proto není
potvrzovací controller input.

Route prior a screen branch byly následně označeny na stejných `case_id`:

- random natural-prevalence batch: gate coverage 2 % (3/150);
- geometry-stratified batch: coverage 9,7 % (29/300);
- left confirmation: 27/31 (87,1 %);
- right confirmation: 2/2, nedostatečný vzorek.

Aktuální offline kontrakt je strict confirmation gate: route prior smí projít
jen při shodné aktuální screen branch, jinak abstain. Model-score audit na
targeted-right batchi přijal `0/180` případů pro `top2_geometry` i kauzální
15-frame pooling. Není to live evidence a neposílá A/D. Nebyl nalezen žádný
hardcoded left/right swap; další práce je audit separability a label prevalence,
ne další threshold tuning.
