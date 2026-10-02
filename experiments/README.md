# experiments/

Experiment configurations and run outputs. **No experiments have been run.**

## Purpose

Separating experiment configuration from code means a run can be reproduced by pointing at a config file rather than by remembering which arguments were passed. Every entry in `docs/experiment-log.md` references a config here.

## Intended layout

```
experiments/
├── README.md
├── configs/           one YAML file per experiment, committed
│   ├── exp_020_tfidf_logreg.yaml
│   └── exp_040_bert_base.yaml
└── runs/              outputs, gitignored
    └── exp_040_bert_base/
        ├── metrics.json
        ├── training_log.txt
        └── checkpoint/
```

`configs/` is committed. `runs/` is not — it holds checkpoints and large outputs. Final metrics and figures are copied into `evidence/` once a run is accepted.

## Config contents

A config should be enough, on its own, to reproduce the run: dataset and split paths, preprocessing branch, model identifier, every hyperparameter, random seed, and output path.

## Conventions

- One config per experiment ID, named for it
- Configs are committed *before* the run, so the recorded configuration is the one actually used
- A changed setting means a new experiment ID, not an edit to an existing config
- Failed runs keep their config and their log entry

## Status

Phase 0: empty by design. First configs arrive in Phase 2.
