# WD2 Controller Gate — pracovní roadmapa po auditu

Datum auditu: 2026-07-23  
Stav: plán je uložený, další kroky se provádějí postupně a každý výsledek se dopíše sem.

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

- [ ] Zkontrolovat konzistenci 100 branch-affordance labelů opakovaným slepým
      review a změřit shodu anotací.
- [ ] Připravit causal screen-context probe z posledních 1–2 sekund, minimapa
      zamaskovaná, bez action history a bez budoucích frameů.
- [ ] Porovnat single-frame, temporal pooling/TCN a temporal-shuffle baseline.
- [ ] Vyhodnotit leave-one-session/route-group-out, class F1, accepted
      precision/coverage, worst-group výsledky a kalibraci.
- [ ] Pokud probe neprojde, zastavit route-conditioned controller větev a
      vrátit se k label/data auditu.

### P2 — offline route-conditioned selector

- [ ] Použít minimapu pouze jako řídký route prior (`keep_road`, `seek_left`,
      `seek_right`, `arrived`, `uncertain`).
- [ ] Začít pouze high-confidence `seek_left`; pravý hint zatím abstainuje.
- [ ] Spojit route prior s vizuálně nalezenými branch candidates v offline
      selectoru, bez A/D výstupu a bez live zásahu.
- [ ] Logovat abstention, coverage, false branch selection a worst-route výkon.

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

Aktuální krok: **P1 — causal screen-context probe**. P0 baseline, status a
registry jsou hotové; další běh musí být omezený, bez minimapy, action history a
budoucích framů.

Evidence z auditu:

- `.venv/bin/python -m pytest -q` → 52 passed.
- `.venv/bin/ruff check .` → clean.
- aktuální V4 sessions prošly strict recorder validací.
