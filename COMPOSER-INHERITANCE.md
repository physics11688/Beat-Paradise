# Musical structure inheritance contract

User's core direction: inheritance in the OOP sense, not merely retaining weights, and not selecting a different engine at each historical stage. Earlier musical relationships must remain operational. Before a new creative generation, establish an executable regression baseline. Trial 14 remains the last accepted listening reference; Trials 15–20 are not promoted. No production catalog changes.

## Audit of earlier stages
| Trial | Acquired capability / actual mechanism | Treatment |
| --- | --- | --- |
| 1 | Text-to-MIDI: failed horizontal/vertical relationships; tempo and duplicates | Rejected; timing diagnostic remains |
| 2 | RelationLM: generated-data training failed; separate role factorization | Rejected; learn human scores, not failed generated corpus |
| 3 | Joint four-voice sonority, melodic movement | Descendant implementation in Trial 5 joint state and movement heads |
| 4 | Meter, event mask, elapsed age, ties/reattacks/rests | Retained in Trial 5 pitch decoder and parent rhythm masks |
| 5 | Empirical phrase/bar rhythm planner; shared pitch/interval/motion heads | Exact checkpoint, corpus split, vocabulary retained |
| 6 | Whole human-derived rhythm masks, regular 8-bar hypermeter | make_plan, full rhythm plan |
| 7 | Empirical harmonic transitions and phrase profiles, harmonic endpoints | Harmony.prior, guided |
| 8 | Motion costs, register, directed closure | guided(counterpoint=True), motion_cost |
| 9 | Functional cadence and target notes | cadence_plan, guided(functional=...) |
| 10 | Motif recurrence, midpoint and final destinations, connected phrases | linked_plans, guided(linked=True), form_stats |
| 11 | Historical harmonic grammar with replay | exact Trial 11/12 grammar checkpoint |
| 12 | Realizable historical harmonic anchors in same inherited phrase plan | historical.Planner and guided(history=...) |
| 13 | Learned conditional primary and secondary melodic lines | exact Lines checkpoint |
| 14 | Fixed historical accompaniment, learned paired lead/counterline, cadence anchors | original joint decoder and rendering |

This is an audit of actual implemented mechanisms, not a claim that each musical concept is fully learned. Trials 6–10 include hand-authored planning/soft costs and observed rhythm/profile statistics, not separate learned neural modules. Trial 14 retains historical parent accompaniment but regenerates the lead; parent phrase structure is not fully imposed on the new lead. Same-pitch reattacks still lost in generated upper lines. These are unresolved limitations, not reasons to overwrite the whole system.

## Executable parent chain
MusicalFoundation -> DirectedPhraseMusic -> HistoricalMusic -> SymphonicMusic. Each compose calls super().compose. Parent generates from actual old checkpoints and seeds, child consumes that freshly generated score; old reference files are used only for regression comparisons. Instrument and note-grid equality (start/end/pitch/velocity) checked against historical output, exact new-line raster equality against accepted Trial14, and final rendered MIDI note equality. Instrumentation and timing unchanged. Trace real calls to model.context, model.scores, Harmony.prior and motion_cost. Check original cadence anchors and question/answer destinations on the parent, source-phrase exclusion, and bitwise model preservation. Test all nine accepted joint variants across three groups and three symphonic styles. No new training. This is a strict replay test, not an aesthetic quality metric.

## Extension rule
1. An extension must invoke inherited composition capabilities, not just read previous MIDI or reuse a weight tensor. Preserve explicit parent context objects and actual runtime calls.
2. Add a new capability in a separately testable component with an explicit input/output contract and declared parent dependency. Disable it to recover exact baseline. Do not replace a parent method unless the change is separately justified and regression-tested.
3. For new expressive outputs, note equality is required only with the extension disabled. With the extension enabled, verify inherited constraints remain active, and audition matched original/new outputs without automatically excluding them based on statistical scores.
4. Do not equate neural model accuracy with musical understanding. No new historical stage until accepted reference reproduction passes and the listener approves added capability.
5. Freeze accepted baseline artifacts and code revisions; preserve research licensing restrictions. Current CI artifacts expire Dec 30, 2026; workflow depends on them. No durable artifact storage has been added yet.

OOP classes are an engineering organization of prior mechanisms; autonomous discovery of abstract musical structures from scores is still a research goal. The next experiment must explicitly learn a relationship across meaningful phrase units and communicate it to the actual inherited generator, rather than introducing another independent candidate filter.
