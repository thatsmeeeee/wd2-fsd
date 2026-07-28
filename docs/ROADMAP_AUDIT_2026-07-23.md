# WD2 Controller Gate — pracovní roadmapa po auditu

> Historický auditní snapshot. Aktuální pořadí práce a promotion gates jsou v
> [`ROADMAP_2026-07-26.md`](ROADMAP_2026-07-26.md).

Datum auditu: 2026-07-26
Stav: P0–P2 jsou uzavřené jako offline evidence; selector zůstává abstaining a není promotovatelný.

## Výchozí verdikt

Projekt má silnou infrastrukturu pro recorder, validaci dat, offline replay a
bezpečnostní gate. Zatím ale nemá použitelný controller. V3 je offline
referenční artefakt: v open-loop překonává repeat-last jen mírně a při vlastním
rolloutu padá do téměř permanentního neutrálu kvůli action-history/copycat
shortcutu.

Nejbližší výzkumný směr je vision-first architektura:

```text
screen context -> vizuálně průjezdné větve
minimap route -> řídký high-level prior
obojí          -> offline maneuver selector
low-level      -> až potom nová policy bez raw action-history shortcutu
```

Live control, větší model a další ladění ActionGate jsou do té doby mimo plán.

## Pořadí práce

### P0 — reprodukovatelnost a technický základ

- [x] Vytvořit první Git commit; baseline commit je `cd1ae7f`.
- [x] Opravit standardní `pytest` bez ručního `PYTHONPATH=src` — 48 testů prochází.
- [x] Opravit 49 aktuálních Ruff chyb — `ruff check .` nyní prochází.
- [x] Sjednotit checkpoint/runtime config; přidat compatibility assert a sdílený loader.
- [ ] Rozdělit shadow replay na explicitní `expert` a `self` režim, aby se
      nezaměňoval teacher-forced replay za deployment replay.
- [x] Aktualizovat autoritativní status dokument a označit staré běhy jako
      `complete`, `aborted`, `consumed` nebo `sealed` — viz
      [`EXPERIMENT_REGISTRY.md`](EXPERIMENT_REGISTRY.md).
- [ ] Přidat checksums pro manifesty, checkpointy a prostředí (registry běhů je
      nyní založen).

### P1 — nejbližší bounded experiment

- [x] Zkontrolovat konzistenci branch-affordance label kontraktu; všech 1 250
      karet má správný kontrakt, bez route mismatchů. Samostatný route-branch
      field v manifestu neexistuje; 3 chybějící validní frame rows jsou
      explicitně vynechány.
- [x] Připravit causal screen-context probe z posledních 1–2 sekund, minimapa
      zamaskovaná, bez action history a bez budoucích frameů.
- [x] Porovnat single-frame, temporal pooling/TCN a temporal-shuffle baseline.
- [x] Vyhodnotit leave-one-session/route-group-out, class F1, worst-group
      výsledky a kalibraci. Onset timing je s touto sparse anotací
      neestimovatelný a reportuje se jako takový.
- [x] Probe neprošel: temporal varianty nepřekonaly single-frame baseline;
      route-conditioned controller větev zůstává zastavená.

### Výsledek navazující alignment kontroly

Route hint a screen branch label se překrývají pouze ve 144 případech. `seek_left`
je současnou viditelnou `left_branch` potvrzeno v 16/45 případů a `seek_right`
v 10/40. Offline selector proto smí přijmout pouze shodný route prior a
aktuální vizuální branch; jinak musí abstainovat. Před learned selectorem je
nutný paired/calibrated score set na stejných framech.

### P2 — offline route-conditioned selector

- [x] Použít minimapu pouze jako řídký route prior (`keep_road`, `seek_left`,
      `seek_right`, `arrived`, `uncertain`).
- [x] Začít pouze high-confidence `seek_left`; pravý hint zatím zůstává pouze
      diagnostický kvůli malému počtu potvrzení.
- [x] Spojit route prior s vizuálně nalezenými branch candidates v paired
      offline auditu, bez A/D výstupu a bez live zásahu.
- [x] Logovat abstention, coverage a route-group výsledky; false selection je
      v paired human audit gate nulová, ale confidence intervaly ještě chybí.
- [x] Implementovat explicitní offline selector s thresholdy, důvodem,
      confidence a Wilson interval auditorem; selector nemá executor ani A/D
      výstup. Viz [`OFFLINE_SELECTOR.md`](OFFLINE_SELECTOR.md).

### Výsledek model-score auditu

- [x] Vygenerovat grouped held-out score maps pro cílový 180-case batch.
- [x] Otestovat `top2_geometry` route features; selector accepted `0/180`.
- [x] Otestovat kauzální 15-frame screen temporal pooling; selector accepted
      `0/180`.
- [x] Zkontrolovat možný left/right sign nebo label swap; žádný hardcoded swap
      nalezen.
- [ ] Auditovat per-group separabilitu, candidate ordering a directional label
      prevalence před dalším retrainingem.

### P3 — nová low-level policy

- [ ] Trénovat bez raw previous-action vstupu; používat pouze obrazovou historii
      a explicitní high-level route kontext.
- [ ] Převažovat changepoint/onset vzorky, ne jen frame-level steering F1.
- [ ] Přidat brzdové/onset metriky do checkpoint selection; brake nesmí být
      schovaná v celkovém lossu.
- [ ] Auxiliary motion/path/risk heady buď skutečně supervisovat, nebo z modelu
      dočasně odstranit.
- [ ] Každého kandidáta vyhodnotit autoregresivním `gated_self` replayem před
      jakýmkoli dalším krokem.

### P4 — data pro recovery a bezpečné rollouty

- [ ] Teprve po průchodu offline gate připravit human-gated recovery data.
- [ ] Přidat perturbace/recovery scénáře a jejich oddělený split.
- [ ] Natrénovat a auditovat GuardNet.
- [ ] Přidat nezávislý watchdog pro key release, frame freshness a takeover.
- [ ] Live smoke test povolit až po splnění všech předchozích bran.

## Co nyní neotvírat

- Transformer nebo větší GRU.
- Další ladění thresholdů ActionGate pro V3.
- Reintrodukci raw action history.
- Přímý minimap steering/veto.
- Použití consumed release holdoutu pro výběr modelu.
- Dlouhý nebo unattended live běh.

## Research backlog

1. Copycat a causal confusion v behavior cloning.
2. Keyframe/changepoint-weighted imitation learning.
3. Conditional imitation learning s high-level commandem.
4. DAgger, DART a ChauffeurNet pro pozdější recovery/perturbation data.
5. Selective prediction, risk-coverage a kalibrace pro abstaining controller.

## První pracovní úkol

Aktuální krok: **P2 closeout — directional score/label audit**. P0/P1 evidence,
paired review, score calibration, top-2 retraining i temporal pooling jsou
hotové a negativní. Další batch musí být nezávislý a route-grouped; žádný live
běh ani automatické řízení není autorizováno.

Evidence z auditu:

- `.venv/bin/python -m pytest -q` → 57 passed.
- `.venv/bin/ruff check .` → clean.
- aktuální V4 sessions prošly strict recorder validací.
