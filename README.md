# TensorFlow.js QnA

- `src/`: Bun API server, demo, and decision engines
- `scripts/`: model downloads, data preparation, training, and API tester
- `tests/`: TypeScript and Python unit tests
- `data/`: checked-in training examples and regression cases
- `requirements/`: Python dependencies for training and data preparation
- `artifacts/`: copyable model archive and checksum (Git LFS)

Downloaded `model/`, trained `model-finetuned/`, and generated `dataset/`
remain at the repository root.

Download the MobileBERT model used by `@tensorflow-models/qna` with Python 3
(no extra Python packages required):

```sh
python3 scripts/download-model.py
```

The downloader uses the official Kaggle model-file API directly, with the old
TF Hub URL as a fallback. This saves `model.json`, its weight shards, and
`processed_vocab.json` in `model/`. If a transfer fails or you stop it with
Ctrl+C, rerun the same command. Completed files are skipped, and `.part` files
resume from their saved byte offset when the server supports HTTP range requests.
A slow connection is fine as long as data keeps arriving; to allow longer pauses
or more attempts, use `--timeout 90 --attempts 10`.

Use `--output DIR` to save elsewhere or `--base-url URL` to download the same
files from an HTTP mirror. Start with a clean output directory when changing to
an incompatible model or mirror.

If an older checkout gives a TF Hub `404`, pull the updated script or bypass the
redirect in that checkout:

```sh
python3 scripts/download-model.py --base-url https://www.kaggle.com/api/v1/models/tensorflow/mobilebert/tfJs/mobilebert/1/download
```

If the download is unavailable, fetch the tracked archive with `git lfs pull`
or copy the archive and checksum into `artifacts/` from a working checkout.
Verify and extract them from the repository root:

```sh
(cd artifacts && sha256sum -c model-mobilebert.tar.gz.sha256) &&
  tar -xzf artifacts/model-mobilebert.tar.gz
```

## Run offline with Bun

After installing dependencies (`bun install`) and downloading the model once,
run the TypeScript demo:

```sh
bun run demo
```

No local HTTP server or internet connection is needed at runtime. The demo reads
`model.json` and its weight shards through `file://` URLs and redirects QnA's
hard-coded tokenizer request to `model/processed_vocab.json`.
The CPU backend can take a while to warm up on the first load.

## Decision API

With the same dependencies and model files in place, start the offline server:

```sh
bun run serve
```

The server listens on `127.0.0.1:8001` by default. To make it reachable on a
trusted LAN, run `HOST=0.0.0.0 PORT=8001 bun run serve` and use the server's LAN
address in the client. The server has no authentication; don't expose it to the
public internet. Inference uses the bundled local WASM backend by default; set
`TFJS_BACKEND=cpu` to use the slower JavaScript CPU backend instead.

```sh
curl -sS http://127.0.0.1:8001/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"model":"laya","state":"The red ball is inside the blue box.","questions":{
    "color":{"type":"choice","instructions":"What color is the ball?",
      "criteria":{"r":"Red","b":"Blue","g":"Green"}},
    "box":{"type":"noul","instructions":"Is the box blue?"}
  }}' | jq
```

The response contains `model`, `answers` keyed by question ID, and `usage`.
`GET /v1/models` lists `laya`, and errors use OpenAI's JSON error style.
`/v1/decisions` is a custom API, not an OpenAI chat or responses endpoint.

- `choice` ranks labels by matching QnA answer spans against `criteria`. It
  returns `choice: null` if there is no clear match. Use short labels that can
  appear in the passage rather than long scoring rubrics.
- `score` takes an ordered array of 2–20 labels and returns the zero-based
  index of the selected label (e.g. `["Negative", "Neutral", "Positive"]` →
  `2` for positive). It uses QnA span matches first, then a small set of
  offline English cues for common sentiment, frustration, and deadline scales.
  When there is no clear evidence, it returns `score: null`.
- `noul` is a score from 0 to 1 (no to yes). Simple color questions are rewritten
  as “What color …?”; simple “is/are …” questions can be checked against an
  extracted property. Unsupported questions or absent evidence return `0.5`.
  This is not a general-purpose yes/no reasoning model.
- Scores are heuristics, not calibrated probabilities or numerically identical
  to Laya's. `action.act_probability` is `0` for abstentions and `1` when a
  result is selected. `input_tokens` is an estimate; `output_tokens` is `0`
  because QnA extracts text rather than generating tokens.

Requests accept up to eight questions and a 4,000-character `state`. The server
handles one inference at a time; a request arriving while it is busy gets a
retryable `429`.

### Test the API with `data/cases.jsonl`

With the server running, use a second terminal:

```sh
bun run test:cases
# Optional overrides:
bun run test:cases data/cases.jsonl http://127.0.0.1:8001/v1/decisions
```

The tester sends one request per line and compares the answer to `expected`.
It converts object states to JSON text because the API expects a string.
For `noul`, scores above `0.5` mean true and scores below it mean false;
`0.5` is an abstention and does not pass either expectation. For `score`, the
tester compares the returned zero-based index to `expected`; `null` is an
abstention. `score` cases are skipped only when testing an older server that
rejects the type. The summary distinguishes wrong answers from unexpected
abstentions by type. Mismatches and errors cause a nonzero exit status.

## Train a decision model

The trainer reuses the downloaded TensorFlow.js MobileBERT graph as a **frozen
encoder**. It learns a separate ranking head on labeled examples. Training and
serving can both run offline once the dependencies and base model are present.

```sh
python3 -m venv .venv   # if you don't already have one
.venv/bin/python -m pip install -r requirements/training.txt
.venv/bin/python scripts/train-decisions.py --train data/training-demo.jsonl
```

`data/training-demo.jsonl` is a small example dataset for exercising the pipeline,
not a production training set. For real training, supply a separate JSONL file
in the same format as `data/cases.jsonl`: `state`, `type`, `instructions`, `criteria`
where needed, and `expected` (a choice key, a zero-based score index, a boolean,
or `null` to teach abstention). Keep `data/cases.jsonl` out of the training data.
Use `--validation path/to/validation.jsonl` to select the best checkpoint by
top-choice accuracy (breaking ties by log loss). Keep repeated states in the
same split. `--eval-every` and `--patience` control early stopping. `--min-margin` controls when
the head abstains. Compare `selected / examples` (coverage),
`selected_correct / selected` (accuracy on selected answers), and
`argmax_correct / labeled` (accuracy before abstention). High abstention is
not evidence of accuracy, and lowering the margin won't fix incorrect rankings.
Use `--tune-margin` with `--validation` to select an abstention margin on that
split. Keep `data/cases.jsonl` for the final regression check, not for tuning.
The trainer won't overwrite an existing export; use `--output path/to/new-model`
for later runs.

Training shows `tqdm` progress for feature extraction and fitting. Features
are cached in `.feature-cache/` so rerunning with the same model and data can
skip encoding. Use `--no-progress` for quieter logs, or `--no-feature-cache`
to disable caching.

`--device cpu` (the default) fits the head with NumPy. `--device cuda` or
`--device cuda:1` fits it with a compatible CUDA-enabled PyTorch build (install
one for your GPU from [PyTorch](https://pytorch.org/get-started/locally/)).
`--device auto` tries CUDA and falls back to CPU. **The frozen TF.js encoder
still runs on WASM/CPU**, so feature caching saves more time than CUDA on most
runs. Neither option requires changing the Bun server.

`model-finetuned/` contains the local encoder graph, weight shards, tokenizer,
and `decision-head.json`. Start the existing API with that bundle by setting:

```sh
DECISION_MODEL_DIR=model-finetuned bun run serve
# In another terminal:
bun run test:cases
```

The API still serves `laya` and accepts the same payload. Without
`DECISION_MODEL_DIR`, it uses the original QnA heuristics. The trained model
packs the question, criteria, and state together into the encoder's 384-token
window, truncating long inputs; its scores are not calibrated by default.

### Prepare labeled data from Hugging Face

```sh
.venv/bin/python -m pip install -r requirements/dataset.txt
.venv/bin/python scripts/prepare_dataset.py
```

This produces `dataset/train.jsonl`, `dataset/validation.jsonl`, and
`dataset/sources.json`. By default it samples 100 training and 20 validation
examples per source, balancing classes where possible:

| Source | Used for | Dataset card license |
| --- | --- | --- |
| [BoolQ](https://huggingface.co/datasets/google/boolq) | `noul`: passage-grounded yes/no questions, using original labels | CC BY-SA 3.0 |
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | `choice`: gold spans with distractors from the same passage; annotated unanswerable examples teach abstention | CC BY-SA 4.0 |
| [Bitext Customer Support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | `choice`: route customer requests to broad teams using the published categories | CDLA Sharing 1.0 |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) | `score`: clean single-label examples for neutral, annoyance, and anger | Apache 2.0 |

Use `--sources boolq squad bitext goemotions sst5` to also include
[SetFit SST-5](https://huggingface.co/datasets/SetFit/sst5) five-level movie-review
sentiment **only after reviewing its upstream terms**; the mirror does not
list a license. The other license labels above are from the dataset cards;
check terms and attribution before sharing generated data. The labels for
Bitext routing and SQuAD distractors are derived rather than original annotations
for these exact tasks, and GoEmotions is not an anger-intensity benchmark.

The script pins revisions, caches the raw files in `.dataset-cache/`, and
records provenance on each row. Once cached, rerun with `--offline`. Pass
`--out-dir dataset-small --train-per-source 10 --validation-per-source 3` for
a quick pilot. It uses official validation splits where available and holds
out entire Bitext intents otherwise. No exact normalized state is reused
across outputs or from `data/cases.jsonl`. This does not detect paraphrases.

Train a new bundle without overwriting the demo model:

```sh
.venv/bin/python scripts/train-decisions.py --train dataset/train.jsonl \
  --validation dataset/validation.jsonl --tune-margin \
  --device auto --output model-finetuned-v3
```

Encoding hundreds of rows on CPU can take tens of minutes on the first run.
For better accuracy, add task-matched examples and hard negatives (similar
inputs where a changed fact or negation flips the answer), plus genuine
abstentions. Evaluate by question type against the original QnA engine.
If the frozen head still ranks answers poorly, the next model change to try
is fine-tuning a cross-encoder that scores each candidate against the state;
GPU acceleration alone does not improve accuracy.

## Unit tests

```sh
bun test
.venv/bin/python -m unittest discover -s tests
```
