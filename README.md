# MechParser
This is the official code of the NeurIPS 2026 paper "MechParser: A Vision-Language Framework for Parsing Chemical Reaction Mechanism Diagrams". This repository consolidates synthetic data generation, Qwen3-VL training, SAM3 + OCSR inference, SM-SMARTS parsing, and model evaluation.

## :sparkles: Highlights
<p align="justify">
In this work, we present MechParser, a vision-language framework that converts chemical reaction mechanism diagrams drawn with curved electron-pushing arrows into SM-SMARTS (Sequential Mechanism-Aware SMARTS), a machine-readable representation that encodes electron flow and atom state changes as a cumulative string sequence. At its core, MechParser-VL uses a left-right visual prompt, which places the arrow-bearing diagram alongside an atom-indexed reference, to separate dynamic arrow reasoning from static atom identification. It is trained with a four-stage curriculum on over 300K samples from a geometry-aware synthetic data pipeline and an expert-annotated real-world dataset. On real literature diagrams, MechParser-VL reaches 80.1% equivalence-aware exact match (EA-EM) and 88.6% arrow F1, compared with 51.7% and 57.9% for the strongest zero-shot VLM, Gemini 2.5 Pro.
</p>

![visualization](figure/overview.png)
<div align="center">
Overview of MechParser: a mechanism diagram from the literature is parsed into stepwise SM-SMARTS.
</div>

![visualization](figure/pipeline.png)
<div align="center">
MechParser pipeline and training curriculum: (a) SAM3 arrow removal and OCSR, (b) left-right visual prompt and arrow prediction by MechParser-VL, (c) curriculum training.
</div>

:sparkles::sparkles: Please check out our work on versatile and multimodal information extraction from the chemical literature using a multi-agent system named ChemEAGLE: [paper](https://arxiv.org/abs/2507.20230), [code](https://github.com/CYF2000127/ChemEagle)!

### 🧩 Pipeline Overview
The implemented end-to-end path is:

```text
cropped mechanism diagram
  -> SAM3 arrow removal
  -> MolNexTR OCSR
  -> atom-mapped SMARTS and indexed RDKit reference
  -> left-right visual prompt
  -> Qwen3-VL arrow prediction
  -> cumulative SM-SMARTS
```

Raw-PDF figure extraction, cross-figure mechanisms, and catalytic-cycle layout
reconstruction are outside the current pipeline.

## :rocket: Using the code
### Using the code
Clone the following repository:
```bash
git clone https://github.com/CYF2000127/MechParser.git mechparser
```

### Requirement
1. Python 3.11, Linux, and an NVIDIA GPU are recommended. CUDA 12.8 matches the provided PyTorch wheel index. Create and activate an environment, then install the requirements:
```bash
cd mechparser
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python scripts/validate_install.py
pytest -q
```

2. FlashAttention 2 is optional. The training and inference code falls back to SDPA when it is unavailable:
```bash
python -m pip install flash-attn --no-build-isolation
```

3. Model weights. The MolNexTR inference implementation is included directly in this repository, so it is not installed through the legacy MolScribe package and does not inherit that package's obsolete `torch<2.0` metadata constraint. Model weights are not stored in Git and there is no default download source: supply the MolNexTR checkpoint with `--ocsr-checkpoint`, or name a Hugging Face repository with `--ocsr-repo`. SAM3 downloads its official weights unless `--sam-checkpoint` points at a local file.

### Repository layout
```text
mechparser/                 End-to-end inference and SM-SMARTS parser
src/                        Qwen3-VL SFT/GRPO training implementation
scripts/                    Data generation, training, inference, and evaluation
configs/                    DeepSpeed and path configuration templates
examples/                   20-diagram example subset with expected metrics
tests/                      Lightweight parser regression tests
figure/                     Figures used in this README
```

### Configuration
Copy the path template and edit it for the local machine or cluster:

```bash
cp configs/paths.env.example .env
source .env
```

All model, data, output, partition, and GPU-resource paths can be overridden by `MECHPARSER_*` environment variables. No script depends on any absolute path from the environment the experiments were run in.

### Example usage of the model
Run a merged model or a PEFT adapter on one cropped mechanism diagram:

```bash
python -m mechparser input.png \
  --output outputs/example \
  --llm-model /path/to/merged-model-or-adapter \
  --sam-device cuda \
  --ocsr-device cpu \
  --llm-device cuda
```

Use local weights instead of automatic downloads:

```bash
python -m mechparser input.png \
  --output outputs/example \
  --llm-model /path/to/qwen-or-adapter \
  --sam-checkpoint /path/to/sam3.pt \
  --ocsr-checkpoint /path/to/molnextr.pth
```

Passing a directory processes all supported images and writes `summary.json`.

The pipeline builds a left-right visual prompt from the input diagram: the original arrow-bearing diagram on the left, and the atom-indexed structure recognized by OCSR on the right:

![visualization](examples/images/0721_Knoevenagel-aldol-addition.png)
<div align="center">
Example left-right visual prompt (Knoevenagel aldol addition, from the example subset).
</div>

MechParser-VL then predicts the ordered list of curved arrows. Its output for this diagram (from [`examples/predictions.json`](examples/predictions.json)) is:

```text
[Arrow 1: Start: Single Bond between atoms [H:0] and [O:1] -> End: Single Bond between atoms [O:1] and [C:2];
 Arrow 2: Start: Double Bond between atoms [C:2] and [C:4] -> End: atom [C:11];
 Arrow 3: Start: Double Bond between atoms [C:11] and [O+:13] -> End: atom [O+:13]]
```

The arrows are merged with the OCSR SMARTS into one cumulative SM-SMARTS step per arrow (`A`, `B`, `C`, ...). For every input image `<name>`, the output folder contains:

```text
<name>_result.png    the left-right visual prompt
<name>_data.json     OCSR prediction, input SMARTS (final_smarts), arrow_prediction and step_smarts
summary.json         per-image smarts, arrow_prediction and step_smarts (directory input only)
```

### Bidirectional SM-SMARTS parser
Encode an atom-mapped scaffold and ordered arrows:

```bash
python -m mechparser.smsmarts \
  --smarts '[O-:1]-[C:2]' \
  --arrows '[Arrow 1: Start: atom [O-:1] -> End: Single Bond between atoms [O-:1] and [C:2]]'
```

The output lists one cumulative SM-SMARTS step per arrow:

```text
Input SMARTS: [O-:1]-[C:2]
Arrows:       [Arrow 1: Start: atom [O-:1] -> End: Single Bond between atoms [O-:1] and [C:2]]

A: [aO-:1];[C:2]
```

Decode cumulative steps:

```bash
python -m mechparser.smsmarts --decode \
  --smarts '[O-:1]-[C:2]' \
  --steps-json '{"A":"[aO-:1];[C:2]"}'
```

The decoder recovers the arrow operations and their edits:

```json
{
  "base_smarts": "[O-:1]-[C:2]",
  "arrows": "[Arrow 1: Start: atom [O-:1] -> End: Single Bond between atoms [O-:1] and [C:2]]",
  "operations": [
    {
      "label": "A",
      "start": "atom [O-:1]",
      "end": "Single Bond between atoms [O-:1] and [C:2]",
      "signature": {"source": "atom", "target": "bond", "new_bond": false},
      "edits": {"prefixes": {"1": "a"}, "bonds": {"1-2": ";"}, "delta_atoms": []}
    }
  ]
}
```

The base SMARTS is required for decoding because legacy SM-SMARTS annotations replace native bond symbols. For example, `_` records that a bond became single but does not encode whether its original type was double or aromatic. Supplying the OCSR scaffold removes that ambiguity. The decoder validates arrow-type-specific conservation signatures, including concerted bond-to-bond and bond-to-new-bond transfers.

## :fire: Experiments

### Data preparation
The default data layout is:

```text
data/
  stage1/
    arrow_train.json
    arrow_eval.json
    images/
  stage2/
    arrow_train.json
    arrow_eval.json
    images/
  real/
    mixed_train.json
    grpo_train.json
    real_eval.json
    images/
```

Manifests follow the LLaVA conversation schema and may contain relative image paths resolved against the corresponding image folder, or absolute image paths.

#### Synthetic data generation
The source CSV must contain `SMILES` and `pubchem_cid` columns.

1. Generate Stage 1 single-arrow data:
```bash
python scripts/generate_single_arrow.py \
  --csv /path/to/pubchem.csv \
  --output-dir "$MECHPARSER_DATA_ROOT/stage1" \
  --num-train 300000 \
  --num-eval 10000 \
  --seed 42
```

2. Generate Stage 2 multi-arrow data while excluding Stage 1 molecules:
```bash
python scripts/generate_multi_arrow.py \
  --csv /path/to/pubchem.csv \
  --output-dir "$MECHPARSER_DATA_ROOT/stage2" \
  --exclude-manifest "$MECHPARSER_DATA_ROOT/stage1/arrow_train.json" \
  --exclude-manifest "$MECHPARSER_DATA_ROOT/stage1/arrow_eval.json" \
  --num-train 200000 \
  --num-eval 500 \
  --workers 16 \
  --seed 42
```

Both commands write `generation_metadata.json` containing source, seed, requested counts, and generated counts. Generation failures are skipped, so generated counts may be below requested counts.

### Training
The defaults reproduce the four-stage training configuration reported in the paper:

| Stage | Data | Method | Key defaults |
|---|---|---|---|
| 1 | 200K single-arrow synthetic | LoRA SFT, vision tower frozen | 2 epochs, LR 1e-4, 3% warmup |
| 2 | 100K multi-arrow synthetic | Vision + language LoRA SFT | 2 epochs, LR 5e-5 (vision-side LoRA 2x lower), 3% warmup |
| 3a | 3K synthetic + 620 real | Mixed LoRA SFT | 3 epochs, LR 2e-5, 5% warmup |
| 3b | 420 disjoint real diagrams | GRPO | 8 epochs, 6 generations, LR 1e-6, KL beta 0.04, temperature 1.1 |

Every stage uses LoRA rank 32 / alpha 64 / dropout 0.05, AdamW with a cosine schedule, DeepSpeed ZeRO-2, and a per-device micro-batch of 8 across 6 GPUs for an effective global batch of 48. Gradient accumulation is derived from `GLOBAL_BATCH / PER_DEVICE / num_gpus`, so the effective batch stays at 48 if the GPU count changes.

1. Run one stage interactively or inside an allocation:
```bash
scripts/train_stage1.sh
scripts/merge_stage.sh \
  "$MECHPARSER_OUTPUT_ROOT/adapters/stage1" \
  "$MECHPARSER_BASE_MODEL" \
  "$MECHPARSER_OUTPUT_ROOT/merged/stage1"

scripts/train_stage2.sh
scripts/train_stage3a.sh
scripts/train_stage3b.sh
```

2. Or submit the complete dependency chain on Slurm:
```bash
source .env
scripts/submit_four_stage.sh
```

The driver submits:

```text
Stage 1 -> merge -> Stage 2 -> merge -> Stage 3a -> merge -> Stage 3b -> final merge
```

GPU resources are passed explicitly by `submit_four_stage.sh`. Training-time evaluation is disabled by default so final test data cannot affect checkpoint selection. Set `MECHPARSER_ENABLE_TRAIN_EVAL=1` only with a separate validation split.

### Evaluation
Evaluate a PEFT adapter:

```bash
python scripts/evaluate_arrows.py \
  --checkpoint /path/to/adapter \
  --eval_json /path/to/eval.json \
  --image_folder /path/to/images \
  --max_new_tokens 512 \
  --output_json outputs/eval_adapter.json
```

Evaluate a merged/base model:

```bash
python scripts/evaluate_arrows.py \
  --base_model /path/to/model \
  --eval_json /path/to/eval.json \
  --image_folder /path/to/images \
  --output_json outputs/eval_model.json
```

The evaluator reports two sample-level exact-match numbers. **EA-EM** (`ea_exact_match`) accepts any linear extension of the partial order that electron-flow chaining induces over the reference arrows, with cyclic components matched modulo rotation; arrow direction, identity and count are never relaxed. **Seq-EM** (`exact_match_normalized`) additionally requires the stored serialization and is therefore strictly stronger. A `shape_breakdown` field splits both by partial-order shape (total order, cycle, branching/disconnected).

Arrow precision/recall/F1 use order-free matching, so a cyclic mechanism reported from a different starting arrow is not penalised at the arrow level; `arrow_f1_positional` retains the positional variant as a diagnostic. The evaluator also reports strict exact match, arrow-count accuracy, entity accuracy, atom accuracy, and bond-type-plus-atom metrics.

### Example subset
[`examples/`](examples) contains 20 real mechanism diagrams with their expert annotations (`ground_truth.json`), the model output (`predictions.json`), and the metrics the evaluator produces on them (`metrics.json`), so the output format and the metric definitions can be checked without the full corpus. See [examples/README.md](examples/README.md).

### Tests
```bash
pytest -q
python scripts/validate_install.py
bash -n scripts/*.sh
```

The parser tests cover atom-to-bond, bond-to-atom, bond-to-bond, atom-to-new-bond, bond-to-new-bond, and invalid unpaired edits. Full GPU inference requires the external model weights and is intentionally not part of CPU unit tests.

## :mag: Visualization
We also show some qualitative results of our method below:

![visualization](figure/vlm_comparison.png)
<div align="center">
Qualitative comparison with GLM-4.6V, GPT-5 and Gemini 2.5 Pro on representative real-world diagrams.
</div>

![visualization](figure/arrow_removal.png)
<div align="center">
Effect of SAM3 arrow removal on OCSR: predictions on raw arrow-bearing diagrams versus arrow-removed diagrams, compared with the ground truth.
</div>

## :warning: Acknowledgement
Our code is based on [Qwen-VL-Series-Finetune](https://github.com/2U1/Qwen-VL-Series-Finetune), [MolNexTR](https://github.com/CYF2000127/MolNexTR), [SAM3](https://github.com/facebookresearch/sam3), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), and [RDKit](https://github.com/rdkit/rdkit). Thanks for their great work!

## :page_facing_up: License
The MechParser code and the consolidated Qwen-VL training code are released under Apache License 2.0. External models and libraries retain their respective licenses.

## ✅ Citation
```bibtex
@inproceedings{chen2026mechparser,
  title={MechParser: A Vision-Language Framework for Parsing Chemical Reaction Mechanism Diagrams},
  author={Chen, Yufan and Lu, Shing Hin and Yuan, Yujian and Leung, Ching Ting and Gao, Hanyu},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
