# Reproducing the paper

All runs use harness v1.6 (the only one in this release), 512-pixel cameras, each benchmark's own step budget and one
episode per scene. Direct writes its program in 20 minutes, Online acts live for 40, and RUA-RSI and RUA-RSI-Meta
have 40 minutes for stage 1 and 30 for the live stage.

## Held-out LIBERO scenes

The sets in `benchmarks/v1/` were drawn by `scripts/sample_libero_max.py`, `scripts/make_test_sets.py` (round 1) and
`scripts/make_test_sets_round2.py` (round 2) from metadata only, before any method ran on them. The development sets
(`libero_max100.json`, `libero_pro80.json`, `libero_plus112.json`) share no scene with them.

```bash
rua-rsi batch --spec configs/libero/heldout_max100c_opus.yaml --gpus 0-7 --jobs-per-gpu 2 --out runs/heldout_max100c_opus
rua-rsi batch --spec ... --out runs/heldout_max100c_opus --resume    # keep finished runs, rerun interrupted ones
python scripts/analyze_batch.py runs/heldout_max100c_opus             # success, time and cost by method, failure kinds
```

`summary.md` in the batch folder has one row per run, with the time of each stage and the cost of both. The scene sets name
their LIBERO-MAX cases, and a scene that loads as another case stops with an error, so
`RUA_RSI_LIBERO_MAX_CASES` is only needed for a single run typed by hand.

| Specs | Scenes | Methods |
| --- | --- | --- |
| `heldout_max100b_opus`, `heldout_max100c_opus`, `heldout_pro_test160_opus`, `heldout_plus_test280_opus` | round 1: 640 | Direct, Online, RUA-RSI, RUA-RSI-Meta |
| `round2_max_lite500_opus`, `round2_pro_test160b_opus`, `round2_plus_test280b_opus` | round 2: 940 | Direct, RUA-RSI, RUA-RSI-Meta |
| `astra_max100c`, `astra_pro_test160` | 260 | the same, GPT-6 Astra |
| `argon_max100c` | 100 | the same, Gemini 4 Argon (twice the time limits) |
| `continuous_max100c_opus`, `continuous_pro_plus_opus` | 540, in sequences of 25 to 40 | RUA-RSI-Continuous, from an empty start and from the Meta Harness |

**Outside baselines.** Show-Harness runs its own zero-shot stack on the same scenes
(`python -m rua_rsi.baselines.showharness batch --set <scenes> --profile opus_bedrock --out <dir>`, with
`configs/baselines/`). π<sub>0.5</sub> is openpi's `pi05_libero` checkpoint behind openpi's policy server
(`python -m rua_rsi.baselines.openpi_vla batch --set <scenes> --out <dir> --server ws://localhost:8000`). Both use the
same reality server, step budget and success check as the methods above.

## RoboCasa365

```bash
export RUA_RSI_ROBOCASA_PYTHON=/path/to/robocasa-venv/bin/python RUA_RSI_RC_PRACTICE_PYTHON=$RUA_RSI_ROBOCASA_PYTHON
rua-rsi batch --spec configs/robocasa/heldout.yaml --gpus 0-7 --out runs/robocasa_heldout     # Direct, Online, RUA-RSI
rua-rsi batch --spec configs/robocasa/meta_opus.yaml --gpus 0-7 --out runs/robocasa_meta_opus # RUA-RSI-Meta
```

## RoboDojo

`rua_rsi/robodojo/driver.py` runs the agent for each episode that Isaac Sim opens on the Windows side
(`win_main.py`), with only files crossing between the two. `run_methods.sh` runs Online and the live stage of RUA-RSI on
a list of tasks; `run_x5_stage1.sh` runs stage 1 ahead, with RoboDojo's ARX X5 arms in the agent's world, and
`run_x5_full.sh` the live stage from it.

## Meta Harness

A Meta Harness is a general `harness.md` and skill library that every rehearsal can start from. It is evolved before
the test, on development scenes only: a proposer agent reads every version's code, scores and episode records and
writes a new version, live agents with that version (mode `meta_real`) score it on training scenes, and versions are
selected on validation scenes the proposer never sees.

```bash
RUA_RSI_META_PROPOSER_PROMPT=meta_proposer_libero.md python -m rua_rsi.meta.evolve --benchmark libero \
    --train meta_train/libero_dev_train --val meta_train/libero_dev_val --seed-from meta/frozen/libero_opus_worlds_v3 \
    --out runs/meta_libero --iterations 10 --candidates 2 --backend claude --auth bedrock --model us.anthropic.claude-opus-5-5
```

A second model reviews every change for content that is specific to the training tasks: give its key in
`RUA_RSI_CRITIC_API_KEY` (Gemini by default, `RUA_RSI_CRITIC_MODEL` and `RUA_RSI_CRITIC_ENDPOINT` for another), or pass
`--no-critic`. Each version's `meta.json` says whether it was reviewed.

`meta/frozen/libero_opus_worlds_v3` was evolved first in worlds the agent built from development scenes
(`--benchmark sim`), and `meta/frozen/libero_opus_v9` is the version selected on validation. The RoboCasa365 harnesses
were evolved the same way on `meta_train/casa_dev_train` and `casa_dev_val` (`--benchmark robocasa`,
`meta_proposer_robocasa.md`).
