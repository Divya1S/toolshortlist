# ToolShortlist

**A small, fast model that helps an AI assistant pick the right tools for a request.**

Status: work in progress. The testing setup and the first trained models are done; an installable package and a live demo come next. See [Progress](#progress).

## The problem

AI assistants increasingly get work done by calling tools: searching the web, reading a file, booking a meeting, looking something up in a database. One assistant can be connected to hundreds or thousands of them. It cannot read every tool's description each time it gets a request, so most systems first pick a shortlist of likely tools and show the assistant only those.

That shortlisting step is where many failures begin. A public study of assistants working with real tools ([LiveMCPBench](https://arxiv.org/abs/2508.01780)) found that nearly half of all failures came from picking the wrong tools in the first place. If the right tool never makes the shortlist, the assistant cannot use it, however capable it is.

## What this project does

ToolShortlist trains a small model to do that shortlisting. It reads a request and returns the ten or so tools most likely to help, out of thousands.

Three goals shape the work:

- **Small and cheap to run.** The model is designed to run on an ordinary laptop without a graphics card, so it can sit in front of any assistant at no cost. Speed measurements are part of the next stage.
- **Fair testing.** The model is judged on collections of tools it never saw while learning, not on material it may have memorised.
- **Honest reporting.** Results are reported as they come, including the ones that went against expectations.

## How it works

1. **Learning material.** The model learns from about 200,000 example requests, each paired with the tool that answers it, taken from a public dataset ([ToolRet](https://arxiv.org/abs/2503.01763)).
2. **A fairness check before training.** Parts of the public test turned out to reuse tools, and even requests, from the learning material. The test was therefore split into the parts the model could have seen and the parts it could not, and only the second counts as a fair test. 1,034 learning examples that repeated test requests were removed.
3. **Training.** Models of three sizes were trained on free cloud computers (Kaggle).
4. **Comparison.** Every model is scored the same way as well-known alternatives: standard keyword search and ready-made models of up to three times the size.

Scores run from 0 to 100 and reward putting the right tools near the top of the shortlist.

## Results so far

Measured on 4,410 requests from 28 tool collections the model never saw during learning:

- **The best version so far scores 28.4**, against 20.7 for standard keyword search and 21.3 for a ready-made model three times its size. This comes from a single training run, which still has to be repeated to confirm it. Full tables are in [results/baselines.md](results/baselines.md).
- **The measurements hold up.** The test setup reproduces the published scores of two reference methods to within 0.2 points, and the trained models give the same scores when re-checked on a second machine.
- **One finding went against expectations.** A common training technique, giving the model tricky wrong answers to practise on, made it worse here. It learned a shortcut: in the learning material, tool descriptions with field names starting with `api_` only ever appeared as wrong answers, so the model learned to ignore any tool described that way, including correct ones in the test. The best version is trained without that technique. The [third report](docs/Report3.pdf) describes how this was traced.
- **On real-world tools the evidence is still thin.** On a smaller test of 94 tasks over 527 real tools, the best version finds the right tools more often than keyword search, but the test is too small to separate it from larger ready-made models.

## Progress

Done:

- Testing setup, fairness check and comparisons with existing methods
- First trained models in three sizes
- Analysis of what went wrong, written up in three progress reports

Next:

- Repeat the best training run to confirm it, and finish the remaining comparisons
- A hand-written test of about 150 requests over real tool servers
- A study of where the model still fails, with examples
- An installable package, a connector that plugs into AI assistants, and a demo that runs in a web browser

## How it compares to other work

Others have trained models for picking tools, most of them much larger and run on graphics cards ([ToolRet's authors](https://huggingface.co/mangopy), [toolrank](https://github.com/yasinyaman/toolrank)). Small ones exist too, but they have been tested on a few dozen tools ([ToolScout](https://huggingface.co/nuhmanpk/toolscout-bge-small)). ToolShortlist sits in between: a small model, tested on tens of thousands of tools, with the fairness check described above.

## Reports

- [Progress report, stages 0 to 2](docs/progress-report-stages-0-2.pdf) (2 November 2026)
- [Second report: a check of the first results](docs/Report2.pdf) (17 November 2026)
- [Third report: why a common training technique hurt](docs/Report3.pdf) (1 December 2026)
- [Full result tables](results/baselines.md) and [the fairness check](results/data_audit.md)

## What is in this repository

| Folder or file | Contents |
|---|---|
| [`src/toolshortlist/`](src/toolshortlist/) | The code: loading the data, the fairness check, training and scoring |
| [`configs/`](configs/) | One settings file per experiment |
| [`notebooks/`](notebooks/) | The notebook used to train models on Kaggle |
| [`results/`](results/) | Every score, written by the scripts; the tables are generated from these files |
| [`runs/`](runs/) | Training logs (the trained models themselves are not stored here) |
| [`scripts/`](scripts/) | Helper scripts for the analysis and the reports |
| [`docs/`](docs/) | Progress reports and diagrams |
| [`tests/`](tests/) | Automated checks for the scoring code |
| [`PROJECT.md`](PROJECT.md) | The full project plan |
| [`DATA.md`](DATA.md) | The datasets, where they come from and their licences |

## Run it yourself

You need [uv](https://docs.astral.sh/uv/), about 2 GB of free disk space, and an internet connection the first time, when the datasets and models are downloaded automatically.

```sh
uv sync --frozen        # install the exact versions of everything used
sh scripts/stage1.sh    # run the automated checks, the fairness check and every comparison
```

The first run takes about an hour on a laptop; later runs take minutes, because intermediate results are saved. Training runs on Kaggle with [the notebook](notebooks/train_kaggle.ipynb), which explains what to run and what to bring back.

## Data and licences

- The learning material and the main test come from ToolRet, whose files state no licence. They are therefore never stored in this repository: the scripts download them when needed.
- The real-world test, LiveMCPBench, is published under the Apache 2.0 licence.
- The licences of the starting models are listed in [DATA.md](DATA.md).

## Author

Divya Rajput
