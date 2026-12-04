# Reasoning-behaviour steering vectors for multilingual Indian riddles

Do the reasoning behaviours of a thinking LLM backtracking, expressing uncertainty, testing examples live in the same directions in activation space when the model reasons in an Indian language as when it reasons in English? And can pushing those directions change what the model does?

This repo runs that experiment end to end on one machine: a single GPU, Kaggle's free TPU, or Kaggle's free GPUs. Both models the 7B reasoner and the 9B annotator run locally on that hardware; no API is involved. To run it all from a notebook, open [`notebooks/kaggle_riddle_steering.ipynb`](notebooks/kaggle_riddle_steering.ipynb)

## The question

Two papers meet here.

**The dataset.** [The Riddle of Reflection](http://www.lrec-conf.org/proceedings/lrec2026/pdf/2026.lrec2026-1.430.pdf) (LREC 2026) is 96 traditional riddles in each of seven Indian languages, plus four human-curated context-reconstructed variants per riddle. Its headline finding is a paradox: a model's accuracy is *inversely* related to its ability to spot its own mistakes. Gemini 2.5 Pro scores 39% accuracy but rejects only 4.3% of its own wrong answers; LLaMA-4-Scout scores 10% and rejects 42%. The paper ends by saying models need to recognise their own limits, and offers no fix it only evaluates closed API models, so it cannot look inside them.

**The method.** [Understanding Reasoning in Thinking Language Models via Steering Vectors](https://arxiv.org/abs/2506.18167) labels every sentence of a reasoning chain with one of six behaviours, takes a difference-of-means direction in the residual stream, and adds or subtracts it at inference time to turn that behaviour up or down. It was validated only on DeepSeek-R1-Distill models, and only in English.

So there are two open claims:

1. **Transfer.** Are these behaviour directions language-independent? Nobody has checked outside English.
2. **Causality.** The dataset paper found overconfidence and asked for a remedy. The method paper has an `uncertainty-estimation` vector sitting right there. Does turning it up raise the true negative rate?

The second is the one the dataset authors could not test, because Gemini and LLaMA-4 give no activation access. An open 7B distill does.

## What the pipeline does

```
01_generate   riddles ──> reasoning traces                     reasoner (7B)
02_annotate   traces  ──> behaviour-labelled spans             annotator (31B)
03_extract    spans   ──> steering vectors + layer choice      reasoner   (per behaviour)
04_steer      vectors ──> steered generations + self-eval      reasoner   (every behaviour)
05_analyze    all     ──> dose-response, gates, figures        annotator (31B) for the labelling
```

Each stage writes JSONL and resumes from what is on disk, so an interrupted job is restarted with the same command.

### Outcomes measured

All six behaviours are steered, one at a time, each against the same `alpha = 0` control. For each one:

- **behaviour fraction** — share of chain characters carrying the steered label, paired per riddle against the `alpha = 0` control
- **accuracy** — strict and lenient, as a guardrail rather than a headline
- **self-evaluation TPR/TNR** — whether the model can tell its own wrong answers are wrong, under steering
- **degeneration** — repetition, truncation, chain length, script drift, so a vector that is merely breaking the model is not mistaken for a working intervention
- **selectivity** — change in *every* behaviour, because steering one direction should move that one most. With all six steered this becomes a 6 × 6 matrix (`selectivity.csv`)

### Two deliberate departures from the method paper

**Layer selection uses real activation patching.** The paper approximates the patching effect with a gradient, but KL divergence has zero gradient at the clean point, so that approximation is not well defined for its own stated metric. Here true KL of the next-token distribution is measured with the vector added. To keep it affordable, only the first labelled span per chain is used, within a window ending at that trigger, and clean logits are computed once per chain and reused across layers.

**Split-half reliability is reported.** Each vector is also extracted from two disjoint halves of the positive chains. Their cosine is the noise ceiling: without it, a weak steering result cannot be told apart from a badly estimated vector.

## Hardware

One code path, three backends, chosen by `backend: auto|cuda|tpu|cpu` (default `auto`):

| Backend | Hardware | Reasoner (7B) | (Gemma 2 9B) |
|---|---|---|---|
| `tpu` | Kaggle TPU v5e-8 (8 × 16 GB HBM) | bf16, sharded over the 8 chips | bf16, sharded over the 8 chips) |
| `cuda` | 2 × T4 (Kaggle) | fp16, split across both | fp16, split across both |
| `cuda` | 1 × P100 | fp16, 14.2 of 16 GB | fp16, 14.2 of 16 GB |
| `cuda` | A100 / L4 / local | bf16 | bf16 |


### On Kaggle

Open `notebooks/kaggle_riddle_steering.ipynb` (details and quota advice in [`docs/kaggle.md`](docs/kaggle.md)). The same thing from a terminal, on any of the three runtimes:

```bash
PROFILE=$(python scripts/detect_hardware.py --profile)
./scripts/run_batch.sh --profile "$PROFILE" --profile configs/kaggle/budget.yaml telugu
```
## Layout

```
configs/                   YAML run configurations
configs/kaggle/            hardware profiles (tpu_v5e8, gpu_t4x2, gpu_p100), budget, smoke
docs/Steering_Reasoning_Behaviours_Indian_Riddles.pdf     Article
notebooks/                 kaggle_riddle_steering.ipynb: the whole pipeline (TPU);
                           kaggle_stage3_4_t4x2.ipynb: stages 3 and 4 on GPU T4 x2
scripts/01..05_*.py        pipeline stages, each a CLI
scripts/run_all.sh         all five in order
scripts/run_batch.sh       many languages / variants, stage by stage (traces first)
scripts/run_native.sh      the native-reasoning runs, separately
slurm/*.sbatch             cluster job scripts including a 7-language array
src/riddle_steering/
  config.py                dataclass config, YAML + --set overrides
  data.py                  dataset loading and the sampling split
  prompts.py               riddle, self-eval and annotation prompts
  parsing.py               chain parsing, scoring, script ratios, segments
  model.py                 loading (cuda / tpu / cpu, 4-bit), hardware checks, steering hooks
  generate.py              batched generation with OOM fallback
  device.py                backend detection, TPU SPMD mesh and sharding rules, XLA padding
  annotate.py              local annotator (default) or OpenRouter client, both cached
  vectors.py               difference-of-means, split-half, activations
  patching.py              KL layer sweep and layer selection
  analysis.py              statistics, gates, result tables
  plots.py                 figures
tests/                     unit tests, CPU only
```

## Credits

The dataset is by Abhinav P M, Ojasva Saxena, Oswald C and Parameswari Krishnamurthy (LREC 2026); the steering method is by Constantin Venhoff, Iván Arcuschin, Philip Torr, Arthur Conmy and Neel Nanda. See `CITATION.cff`. This repo is the experiment that joins them; please cite both papers if you use it.

Licensed MIT. The riddle dataset carries its own licence — check the upstream repo before redistributing data.
