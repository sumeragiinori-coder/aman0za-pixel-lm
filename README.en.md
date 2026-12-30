# AmaN0zA — Research on a Quantum-Inspired Pixel-Style Language Model

English | [日本語](README.md)

A research project built on **AmaN0zA SYSTEM**, a Pixel-style language model (UTF-8 text is packed 3 bytes at a time into RGB "pixels"; there is no tokenizer).
Ideas from qubits, qutrits and qudits are added to the model as interchangeable parts and compared, up to an output head that simulates a quantum circuit exactly (1 byte = 8 qubits).
It comes with its own runtime app, **N0A Studio**. Everything trains and runs on a single RTX 3060 (12 GB).

The work currently has three strands:

1. **Our own model**: a 92M-parameter Pixel-style model trained from scratch (pre-training → chat fine-tuning, both finished)
2. **Moving towards quantum properties**: qubit / qutrit / qudit ideas turned into model parts and compared (the idea ledger holds ideas 0–185)
3. **Pixel conversion of a larger model**: an open model (Qwen3.5) as the base, with its input and output swapped for Pixel-style ones (in preparation)

## Usage

| File | Role |
|---|---|
| `N0A_Studio.exe` | Starts the inference server (127.0.0.1:8780) and opens the chat screen. Closing the window stops it |
| `N0A_Train.exe` | Runs data preparation → pre-training → chat fine-tuning according to `train_config.json`. If closed midway, running it again continues where it stopped |

Place the exe files next to the `aman0za` folder (rebuild with `launcher\build.ps1`).

## Trained models

| Name | Contents | Size | Evaluation (bits/byte) |
|---|---|---|---|
| `aman0za-base` | Pre-training (20,000 steps, about 650 million pixels) | 91.8M | 0.895 |
| `aman0za-chat` | Chat fine-tuning from `aman0za-base` (2,000 steps) | 91.8M | 0.687 |

The context is 1,024 pixels (almost 1,024 characters for Japanese). Japanese comes out fluently, but at this size the model often repeats itself or makes things up.

## Model features (improvements over the original [Pixel](https://github.com/Summer110622/Pixel))

Original: [Summer110622/Pixel](https://github.com/Summer110622/Pixel)

- Packing aligned to character boundaries (one Japanese character = one pixel; empty slots are 0xFF)
- Control pixels `(0xFE, 0x00, id)` for BOS / system / user / assistant / EOT
- Byte-embedding input + RMSNorm + RoPE + SwiGLU + KV cache
- The output predicts R → G|R → B|R,G conditionally (fixing the weakness of the original's three independent heads)

## Moving towards quantum properties

The idea ledger is [research/qubit/ideas.md](research/qubit/ideas.md) (in Japanese). Each idea records its class (qubit / qutrit / qudit), contents, the property it aims at, its limits and its status.

- Ideas are parts that can be combined freely with `+` (e.g. `blend+tri+half+ripple`).
  - Bases: `swiglu` (a normal FFN) / `blend` (a layer that uses image-editing blend modes) / `none` (no FFN)
  - Examples of parts: 3- and 4-state collapse (`tri` / `quad`), half collapsed and half undecided (`half`), twist (`twist_angle` / `twist_depth`), shattering future outcomes (`shatter`), folding (`fold` / `thick`), wrapping the collapsed inside the undecided (`wrap`), the shadow of fluctuations (`shadow`), the spread and collision of observation ripples (`ripple`), observing the inside by peeling the shell (`peel`), observation under a strong definition (`define`), an output head that computes each byte as a real 8-qubit quantum circuit (`qbyte`), and quantum versions of the observation and collapse ideas inside that circuit (`qhalf` `qzeno` `qwrap` `qdefine` `qpeel`, and `qlink`, which links the colour channels)
- Every combination is checked by automatic tests before it is used in an experiment:
  - the loss and the gradients are finite
  - future characters do not leak into the computation of the past
  - generating one character at a time gives the same result as computing the whole sequence
- Intermediate results (2026-12-22, 183 training runs): mixing nearby characters along a path other than attention improved on a model with only a normal FFN. The best part was a plain convolution (`conv`, −0.059 bits/byte averaged over 6 runs), ahead of the quantum walk (`qwalk`, −0.030) and the tunnel effect (`tunnel`, −0.026). The first edition's result that the twist beats a normal FFN did not replicate and was withdrawn. The quantum-circuit output head has not improved results at this scale. Details: [Part 4](docs/papers/pdf/04_experiments.pdf) and [Report A](docs/papers/pdf/10_report_a_verification.pdf); statistics: `app/experiments/stats.py`.
- Training method (2026-12-31): with the same small model (swiglu+conv, 3,000 steps), switching the optimizer from AdamW to Muon and raising the learning rate lowered the evaluation bpb, averaged over 3 seeds, from 1.7393 to **1.3135** (Muon, learning rate 5e-3). This met the target of 1.5 or below. Details: [Report B](docs/papers/pdf/11_report_b_proposal_system.pdf).
- Comparison experiments train every kind on the same small model (tiny) with the same data and procedure. Results are saved in `app/experiments/results/`.

```powershell
.venv\Scripts\python.exe app\experiments\test_combos.py
```

```powershell
.venv\Scripts\python.exe app\experiments\blend_compare.py --kinds all
```

## Pixel conversion of a larger model (in preparation)

- Base: Qwen3.5 (tried at 0.8B, then 2B if that works). The inner layers are used as they are; the input and output are swapped for Pixel-style ones and trained.
- The new input starts as a superposition of the original model's tokens (idea 50). The original model acts as a teacher the answers are pulled towards (idea 51).
- A part that holds the per-layer extra input in three bases, R, G and B (idea 52), is ready in `app/convert/rgb_ple.py`.
- Downloaded base models go in `models/_hf/` (not tracked by git) and are deleted once training is over.

## Folder layout

```
aman0za/
  app/                 programs
    pixellm/           the model (codec.py: characters ⇔ pixels, model.py: the network)
    studio/            N0A Studio (server.py + static/index.html)
    experiments/       quantum-idea parts and comparison experiments (blend_ffn.py, blend_compare.py, test_combos.py, results/)
    convert/           parts for the Pixel conversion of a larger model
    prepare_data.py    dataset builder
    train.py           training (--resume to continue)
    pipeline.py        the batch job of N0A_Train.exe
  research/qubit/      the idea ledger and research notes
  design-format/       the standard app design (colours, CSS, template)
  datasets/<name>/     training data (pretrain.bin, sft.bin, manifest.json)
  datasets/_hf_cache/  Hugging Face download cache
  models/<name>/       AmaN0zA SYSTEM models (config.json, model.pt, card.json, train_log.jsonl)
  models/_others/<name>/  other Pixel-family models (install location; shown separately in N0A Studio)
  models/_hf/<name>/   open models used as the base for Pixel conversion (temporary)
  userdata/            chat history and Studio settings
  launcher/            exe sources and build script
  train_config.json    settings of N0A_Train.exe
```

## Design format

The colours and screen design of N0A Studio, packaged so other apps can use them: [`design-format/`](design-format/README.md)

## AmaN0zA SYSTEM and N0A Studio (a twin pair)

N0A Studio is the dedicated runtime app of AmaN0zA SYSTEM; the two form a pair.

- Models trained in this project (`arch` in `config.json` is `aman0za-pixellm-v1`) are shown under "AmaN0zA SYSTEM".
- Other Pixel-family models are added under "Other Pixel models" when their folder is placed in `models/_others/`.
- Formats it does not know how to load are shown as "unsupported". Registering a loader function in `LOADERS` in `app/studio/server.py` makes them usable.

## API

OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (supports `stream: true`).
`max_tokens` is counted in pixels (almost the number of characters for Japanese).

## References

- Original Pixel: https://github.com/Summer110622/Pixel

## Contributors

| Contributor | Role |
|---|---|
| The AmaN0zA project (repository owner, 皇杞 禱璃) | concept, ideas (marked "皇杞 禱璃 案"), decisions on direction, verification requests |
| Claude Opus 5.5 (Anthropic) | design and implementation, ideas (marked "Claude 案"), running and summarising experiments, writing the research ledger and the papers |

Commits carry `Co-Authored-By: Claude Opus 5.5`. The proposer of each idea is recorded in the research ledger (`research/qubit/ideas.md`) as "皇杞 禱璃 案" or "Claude 案".

## Papers (research report series)

`docs/papers/pdf/` holds the research reports (in Japanese): the series Parts 0–6 (start with Part 0, the overview), plus Report A (a summary of the parts comparison) and Report B (the Muon training method and the bpb 1.5 target). Sources are in `docs/papers/src/`; build with `python docs/papers/build.py`. Numbers are filled in automatically from the result files.

## License

- Programs: [Apache License 2.0](LICENSE)
- Design format (all of `design-format/`): [Apache License 2.0](design-format/LICENSE)
- Documents (README, research ledger, paper sources and PDFs): [CC BY 4.0](docs/LICENSE-docs.md)
- Some icons: Feather Icons (MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
- Based on the ideas of the original Pixel (MIT License), but the code is an independent implementation. For training data and trained weights see [NOTICE](NOTICE) (the weights are not included in this repository).


## About this public edition

This repository is the public edition of the AmaN0zA research repository, made from it without the parts that only concern the local machine (no history included).
Left out: the run logs of the night verification, the operation scripts that only run on the PC used for this research (the nightly automatic runs and the copy to the progress page), and the tools of the former papers repository.
Training data and model weights are not included (their contents and sources are recorded in `datasets/*/manifest.json` and `models/*/card.json`).
