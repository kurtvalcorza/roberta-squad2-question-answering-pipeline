# Release verification

`tutorials/roberta_question_answering_colab.ipynb` (`E2E`, **standalone** carrier) is a **release candidate** until
the exact notebook revision has executed top-to-bottom in a clean supported runtime. Unit tests, JSON validation,
code-cell compilation, the generator parity checks and `tools/validate_release_assets.py` are necessary checks but
are **not** runtime evidence under DIMER Notebook Specification 2.2 (REL8). This file is the durable release-gate
record for the notebook.

## Automatic coverage (static, every pull request)

CI runs `tools/validate_release_assets.py`, which checks:

- notebook JSON parses; every code cell compiles as plain Python (no `%`/`!` magics); no persisted outputs or
  execution counts; no unresolved placeholder markers; every code cell is preceded by an explanatory markdown cell;
- exactly one tutorial notebook, named in `tutorials/README.md` with its `E2E` profile, the notebook-spec version
  and the standalone carrier; `metadata.dimer` declares that profile, spec `2.0`, a §3.3 pedagogical mode,
  `standalone: true` and `generated_from` (repository, revision, module SHA-256, generator);
- the standalone carrier (ST1–ST8, PAR1–PAR4): no clone, repository install or repository import on the primary
  path; one cell per carried module (`metrics.py`, `pipeline.py`, `samples.py`), each equal to its source after the
  generator's documented rewrites; the inline `MANIFEST` equal to the committed 7-entry snapshot manifest and the
  inline `PINS` equal to the `pyproject.toml` runtime pins; the notebook byte-identical (on LF) to
  `tools/build_notebook.py` output for its recorded revision; the pinned-install cell with its
  restart-on-stale-import guard; `NOTEBOOK_SOURCE` recorded in exports;
- `MODEL_ID`/`MODEL_REVISION` bound only in the carried module cell (and repeated in the inline manifest, which the
  notebook asserts against the module before fetching), the revision a 40-hex immutable commit, and the same
  identity string in `README.md`, `MODEL_CARD.md` and `docs/WEIGHTS.md` with no stray revisions;
- the profile-specific public-API calls (`stage_missing_files`, `verify_snapshot`,
  `RoBERTaQuestionAnsweringPipeline.from_pretrained(weights_dir=...)`, `fetch_corpus` from the pinned cache path,
  `read_corpus` + `build_sample_dataset(seed=SPLIT_SEED)` / `load_byod_dataset`, `validate_dataset` per split,
  `check_split_disjoint`, `write_dataset_csv`, `pipe.check_fit` per split, `validate_inputs` with the
  `max_answer_tokens` refusal probe, `pipe.answer` with the sanity checks, `null_baseline`,
  `lexical_overlap_baseline`, `pipe.evaluate` on the frozen model and on the validation and test splits after
  adaptation with the F1 assertions, `pipe.adapt` with its explicit hyperparameters, `pipe.evaluate` on the unseen
  questions plus the single-pair `evaluation_report`, `pipe.save_artifact`,
  `RoBERTaQuestionAnsweringPipeline.from_artifact` and the reload-parity assertion, and the provenance fields
  `weight_format`, `weight_sha256` and the `corpus` block), the six expected `outputs/` paths, the learner-facing
  statements (CC-BY-4.0 attribution, extractive reader, the upstream null-vs-span rule, the empty answer, adaptation
  with gold spans, products of softmax masses, not a calibrated probability, the two non-neural baselines, no
  dispersion estimate, the snapshot note, the CC BY-SA 3.0 corpus licence, named exclusions) and the gated-off BYOD
  default; forbidden patterns (credential-in-URL, any `git clone` / `github.com` / repository import on the primary
  path, a mutable `revision='main'`, direct `from transformers import` / `RobertaForQuestionAnswering` /
  `AutoTokenizer` / `start_logits` / `from huggingface_hub import` / `urllib.request` / `zipfile.` / `safetensors` /
  `torch.optim` / `.backward(` / `pipe._model` use **outside the carried module cells**, `trust_remote_code=True`,
  `pickle.load`, `torch.load(` without `weights_only=True`, `extractall(`);
- `STATUS.md`, `README.md` and `tutorials/README.md` agree on one release-status token and no document makes an
  unsupported release-grade, production-readiness or benchmark claim;
- `MODEL_CARD.md` front matter (`model_card_spec: "1.1"`), single H1, the 19 required headings in order, and the
  immutable provenance section.

CI also installs the pinned CPU-only torch wheel plus `transformers`, `tokenizers`, `huggingface-hub`, `safetensors`
and `numpy`, runs `ruff check src tests tools`, `tools/build_notebook.py --check`, and the offline unit suite
(`tests/test_pipeline.py`, `tests/test_adaptation.py`, `tests/test_role_helpers.py`, `tests/test_import_boundary.py`,
`tests/test_notebook_parity.py`; injected encoder, token counter and corpus fetcher, temporary manifests, no weights —
`tests/test_model_backed.py` is skipped without the snapshot). These are source/provenance and unit checks. They are
**not** execution evidence.

## Executor paths

| Path | Runtime | Role |
|---|---|---|
| Google Colab (supported user path) | Colab CPU runtime (CUDA used automatically when present) | The runtime the tutorial is written for; a clean top-to-bottom run here is promotion evidence |
| Kaggle CLI kernel or equivalent fresh container | Fresh CPU or GPU container, Python 3.12 image; the committed notebook executed verbatim in a fresh interpreter with a `google.colab` shim and **no repository checkout** (the notebook is standalone) | Reproducible clean-room executor of the same class; promotion evidence |
| Local harness (pre-flight only) | Workstation, sequential cell executor with a `google.colab` shim, pre-staged pins | Builder pre-flight to catch defects before spending cloud runs; **not** a supported runtime and **not** promotion evidence |

## Supported release verification procedure

Before changing the registry status from `Candidate` to `Release-grade`:

1. resolve the exact PR/commit head under review and confirm static CI is green;
2. open that exact notebook revision in a new CPU or CUDA runtime (Colab, or a fresh-container executor above) with
   **no repository checkout**, an empty Hugging Face cache, and no pre-staged files under the working-directory
   snapshot `weights/roberta-base-squad2/` or the corpus cache `weights/adversarialqa/` (the standalone path writes
   the manifest itself, stages the missing files from the Hub, and fetches the pinned AdversarialQA zip from the
   project site, so neither directory may be seeded);
3. run the notebook top-to-bottom without editing implementation cells (form parameters at their defaults:
   `USE_BYOD = False`, `SPLIT_SEED = 42`, `ANSWER_MAX_TOKENS = 15`, `EPOCHS = 2`, `LEARNING_RATE = 3e-5`,
   `BATCH_SIZE = 16`, `TRAINABLE_ENCODER_LAYERS = 2`);
4. verify that Section 1 reports `NOTEBOOK_SOURCE.repository_revision` equal to the revision recorded in
   `metadata.dimer.generated_from` and that the installed core package versions equal the inline `PINS`
   (= `pyproject.toml`): `torch==2.14.0`, `transformers==5.17.0`, `tokenizers==0.23.2`, `huggingface-hub==1.32.0`,
   `safetensors==0.8.0`, `numpy==2.5.3` (an interpreter restart after the install is expected where the runtime's
   preinstalled torch or numpy differ from the pins);
5. verify every default-path stage completes:
   - pinned runtime installed from the inline `PINS` with no GitHub access;
   - the three carried module cells execute (defining `normalize_answer`, `exact_match`, `f1`, `qa_metrics`,
     `null_baseline`, `lexical_overlap_baseline`, `RoBERTaQuestionAnsweringPipeline`, `verify_snapshot`,
     `stage_missing_files`, `validate_inputs`, `evaluation_report`, `fetch_corpus`, `read_corpus`,
     `build_sample_dataset`, `validate_dataset`, `check_split_disjoint`, `split_dataset`, `load_byod_dataset`,
     `write_dataset_csv`, `gold_texts` and the ceilings) with no import of the repository package;
   - the inline manifest asserted against the module's constants, then `stage_missing_files(WEIGHTS_DIR,
     allow_download=True)` reporting `['model.safetensors']` (and any other absent entry) fetched from
     `deepset/roberta-base-squad2` at the immutable revision, and `verify_snapshot` returning its dict (7 files);
     `from_pretrained(weights_dir=WEIGHTS_DIR)` loading from the verified directory with `source` `local-snapshot`
     and no tokenizer warning (the snapshot has no `tokenizer.json`; `RobertaTokenizerFast` is built from
     `vocab.json`/`merges.txt`);
   - Section 4: `fetch_corpus` fetching the pinned 9,018,914-byte zip (SHA-256 `f4f3c232…`) from
     `adversarialqa.github.io` into `weights/adversarialqa/`, 10,000 + 1,000 raw questions read, and the seeded
     split into 1,000 / 200 / 400 records over 358 / 5 / 16 articles with `check_split_disjoint` reporting no shared
     passage and the three dataset digests `19021a6f…` / `c2ba4720…` / `3598b03c…`; `outputs/…_train.csv`
     written; the four dataset refusal probes each raising `ValueError`;
   - Section 5: the fit check dropping exactly `train-0362` (460 tokens) and nothing else; the ceilings
     (`MAX_QUESTION_CHARS` 500, `MAX_CONTEXT_CHARS` 3000, `MAX_QUESTION_TOKENS` 64, `MAX_CONTEXT_TOKENS` 384,
     `MAX_ANSWER_TOKENS` 64, `DEFAULT_MAX_ANSWER_TOKENS` 15) and `DECISION_RULE` surfaced; `validate_inputs` writing
     `outputs/…_input_manifest.json` (verdict `accepted`, one recorded rejection finding from the
     `max_answer_tokens` ceiling probe); `pipe.answer` on the three authored questions with every sanity check
     `True` (the card-pass smoke returned `Gustave Eiffel`, `1887 to 1889` and the empty answer; a different span on
     another runtime is a finding to record, not a failure);
   - Section 6: the always-null baseline (0.25 / 0.25 — the sample has no unanswerable questions; one gold span, the initial `A`, normalises to the empty string under the SQuAD article-stripping rule), the
     lexical-overlap baseline (exact-match 0.0, F1 ≈ 8.6) and the frozen model's test score (exact-match ≈ 8.0,
     F1 ≈ 12.4, answered rate ≈ 43.5 % on CPU float32), with the cell's assertion that the frozen F1 beats the null
     baseline;
   - Section 7: `pipe.adapt` printing epoch 0 as the frozen model, 14,177,282 trainable of 124,056,578 parameters,
     999 training questions, and a two-epoch history with validation F1 rising and the answered rate reaching
     100 % (≈ 14.1 → 31.6 → 30.9 in the recorded run; `best_epoch` 1);
   - Section 8: `pipe.evaluate` on the validation and test splits with the four-way comparison and
     `outputs/…_evaluation_report.json` written (the cell asserts the adapted test F1 exceeds the frozen one — on
     the sample ≈ 26.5 versus ≈ 12.4, exact-match ≈ 17.3 versus ≈ 8.0, answered rate 100 %);
   - Section 9: six unseen dev questions answered with `pipe.evaluate` returning `measured-small-sample`, the
     single-pair `evaluation_report` verdict `sample-sanity`, `outputs/…_answers.csv` written; `pipe.save_artifact`
     writing `outputs/…_adapter/{adapter.safetensors,manifest.json}` (34 tensors, about 56.7 MB) and
     `RoBERTaQuestionAnsweringPipeline.from_artifact` reloading it with 8/8 identical answers (the cell asserts it);
     `outputs/…_result.json` written with `NOTEBOOK_SOURCE`, the model identity, licence and attribution, the
     snapshot block (`weight_format`, `weight_sha256`), the `corpus` block, the inference-contract items, the
     comparison, the artifact digest, the reload parity, the runtime versions and device;
6. verify the exports exist and the interpretation section matches the observed path;
7. record the notebook Git blob id, commit, runtime (platform, Python, PyTorch, Transformers, device), the model
   identifier and immutable revision, whether the model cache, the weights directory and the corpus cache were clean,
   outcome, produced outputs, the observed metrics (as observations, not a benchmark) and any warning or applicable
   `SHOULD` deviation in the tables below;
8. record no access tokens or other secrets.

A known-failing default path in the supported runtime blocks release (REL11).

## Manual clean-runtime evidence

| Notebook | Commit / notebook blob | Date (UTC) | Executor | Outcome |
|---|---|---|---|---|
| `roberta_question_answering_colab.ipynb` (`E2E`) | `d1e30a5` / `7d2ba4d1` | 2026-09-19 | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-roberta-question-answering` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | **PASSED** — 11/11 code cells ok (1 restart after install cell); 17 files, 507 MB staged from the Hub into a clean cache; comparison {exact_match: {always_null: 0.25, lexical_overlap: 0, frozen: 8, adapted: 16.25}, f1: {always_null: 0.25, lexical_overlap: 8.58, frozen: 12.38, adapted: 25.81}, answered_rate: {frozen: 43.5, adapted: 100}, delta_vs_frozen: {exact_match: 8.25, f1: 13.43}}; reload parity {identical_answers: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-roberta-question-answering/v2/evidence/` in the workspace |
| `roberta_question_answering_colab.ipynb` (`E2E`) | `45eac74` / `c0686c47` | 2026-09-18 | Local pre-flight harness (Windows, CPython 3.12.10, CPU, `google.colab` shim, pins pre-installed) | PASS — pre-flight only, **not** promotion evidence |
| `roberta_question_answering_colab.ipynb` (`TASK-INFERENCE`, superseded) | `9473216` / `5a73f16cf5cd` | 2026-09-14 | Kaggle CPU (`kurtvalcorza/dimer-nb2-roberta-question-answering` v1) | PASSED — 8/8 code cells, 233.8 s; evidence for the earlier inference-only notebook, not for the `E2E` blob |

## Recorded executions

Notebook identity is the Git blob id of `tutorials/roberta_question_answering_colab.ipynb` (verify with
`git rev-parse <commit>:tutorials/roberta_question_answering_colab.ipynb`). Wall times are the sum of per-cell times
reported by the executor and include the model download where it occurred; they are measurements for the stated
runtime, not general estimates.

| Date (UTC) | Commit / notebook blob | Executor | Path exercised | Wall | Outcome |
|---|---|---|---|---|---|
| 2026-12-08 (2026-12-07 22:53:21 UTC start) | `2fbf56975f08242907510fc8c8fdca08a594b941` (branch `deps/transformers-5.17`, unpushed; transformers 5.17.0 / huggingface-hub 1.32.0 lock) / `roberta_question_answering_colab.ipynb` blob `1ddface2d14d6a24478acf6f53e13980274adc27` | Colab CLI 0.8.0 sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-roberta-2fbf569-be4a`), via the workspace `colab-cli-serial-test-suite`; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–12 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (60 locked packages, 73 s); the branch was unpushed, so the suite was fed the committed bytes from `git cat-file` and its Git-blob check passed; input unchanged | Default path only, form fields at their defaults, no overrides; no DAT20 refusal run of this blob | 240.2 s | **One pass, no restart, 0 errors**; 12/12 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. Runtime `torch` 2.14.0+cu130, `transformers` 5.17.0, `cuda:0`; 7 of 7 snapshot files verified at `adc3b06f`. Every printed metric equals the 2026-11-03 run of blob `b8f6141a` (transformers 4.57.6): splits 1,000 / 200 / 400 with `train-0362` dropped, four refusal probes rejected, test F1 always-null 0.25, lexical overlap 8.58, frozen 12.38, frozen forced span 25.28, adapted 25.81, exact match 0.25 / 0.0 / 8.0 / 16.75 / 16.25, validation F1 14.14 → 32.39 → 32.39 (`best_epoch` 2), six new questions F1 29.76, adapter 34 tensors / 56,713,104 bytes, reload parity 8 of 8. New output lines under 5.17.0 / hub 1.32.0: a `Loading weights` progress bar at each model load and the Hub's unauthenticated-request warning. Evidence `docs/execution-evidence/2026-12-08-2fbf569/`: SHA-256 captured → committed: `roberta_question_answering_colab_2fbf569_colab-cli-t4.ipynb` `89595d1b42b924d1c37d3ac96eab587de5c5ec9bd3b7a036f10133d208bc8f4a` → unchanged (no local path); `exec.log` `93215f8dd2bea4e38646cc01545e49c4848978707cdd138173e907ca6cb16d12` → `140ca6858ba5b3c7ff2d9bbed7cb252fd14a24ac53706e7355870e53ba1e86ff` (2 local-path replacements); `run_summary.json` `cba9b1e66fe9a5667f4126f683c86ef122b0d085a3840df3cf6fd53e936922af` → unchanged (no local path). Not exercised: an accepted BYOD input, the DAT20 refusal, optional switches off their defaults, the form widgets |
| 2026-10-29 | `9c3f4adcad69c860110b8d6ed32e8c92d21b991a` (PR #11 head) / `roberta_question_answering_colab.ipynb` blob `148a73601171c76a8015fda9f2b8e20da276eba3` (then-current blob; history, REL14) | Google Colab CLI sequential execution (`colab exec -f`), fresh Colab Tesla T4 (session `suite-roberta-9c3f4ad-be4a`): every code cell run in order in one kernel; not a browser `Run all`, and the CLI records no execution counts, so order is evidenced by `exec.log` (cells 1–12 in order); kernel Python 3.13.16, isolated CPython 3.12.12 (47 locked packages, 57 s); the committed blob fetched at the 40-character SHA and Git-blob verified, input unchanged | Default path only, form fields at their defaults, no overrides | 162.4 s | **One pass, no restart, 0 errors**; 12/12 code cells; VM released (`stop_verified`); the executed notebook's SHA-256 equals `run_summary.json` `executed_sha256`. 7 of 7 snapshot files verified at `adc3b06f`, `cuda:0`; AdversarialQA splits 1,000 / 200 / 400; four refusal probes rejected. Test (n = 400) F1: always-null 0.25, lexical overlap 8.58, frozen 12.38, frozen forced span 25.28, adapted 25.81 (`delta_vs_frozen` F1 13.43, of which null suppression 12.89 and better reading 0.53); exact match 0.25 / 0.0 / 8.0 / 16.75 / 16.25; verdict: adapted vs frozen F1 `improved`, adapted vs frozen forced span `within 1 F1 (not distinguishable without a dispersion estimate)`; validation F1 14.14 → 32.39 / 32.39, `best_epoch` 2; adapter 34 tensors, 56,713,104 bytes; reload parity 8 of 8 identical answers. Evidence `docs/execution-evidence/2026-10-29-9c3f4ad/`: SHA-256 captured → committed: `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_default.ipynb` `d2f9352ddd8ff2fde5bf4d38faf0e378e344929cfc9f1b90d58fbf92f5307c14` → unchanged (no local path); `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_default_exec.log` `880c1f193e5642f3d0168548e62e6879a07d76a6169974b304c0e31a8824a285` → `d99119063b5edfed8b7a272beaa5a9b857d32a4a1653fa25fe89825c85314326` (2 local-path replacements); `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_default_run_summary.json` `bdae981daf90772e3136952e27ad218dee18117e019f33f83deed6481745a3a0` → unchanged (no local path). Not exercised: an accepted BYOD input, optional switches off their defaults, and the form widgets |
| 2026-10-29 | same | same, fresh VM (session `suite-roberta-9c3f4ad-be4a`) | Scripted DAT20 refusal: `USE_BYOD = True`; `BYOD_PATH = '/content/sample_data/california_housing_test.csv'` (set by `--set` on a copy; the run copy differs from the blob in exactly those 2 source lines), and the run copy cut right after the refusing cell `roberta_question_answering-16`, dropping 17 cells (5 code cells), which reproduces `Run all` stopping at the first error | 95.9 s | **Refused as designed** — 7/7 code cells of the cut copy. The 6 earlier code cells completed without an error; the refusing cell printed exactly one `Refused:` line, with no traceback: `Refused: california_housing_test.csv: CSV is missing columns ['answer_start', 'answer_text', 'context', 'id', 'question']; fix the file and run this cell again (the earlier results of this session were removed).`. The suite recorded the halting error as `IsolatedCellRefusal`. `verdict` `PASS`, input unchanged, VM released. Cut copy `run_copy.ipynb` SHA-256 `50aa3fc194da48a9199c340da4ff3560ae1c0c10256e01071b77527f12351454` (Git blob `675bacad`), equal to the summary's `run_copy_sha256`. This run says nothing about the 17 cut cells, which did not run in it. Evidence `docs/execution-evidence/2026-10-29-9c3f4ad/`: SHA-256 captured → committed: `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_refusal.ipynb` `4220202b77170f5929d4d8d9d1fc461381717003cd3a0a850fd53d30d0fce7fa` → unchanged (no local path); `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_refusal_exec.log` `871cd82f4a7095750a2b7ada40c0592d2f9f0ea37fdec88e3d5974bc5de14249` → `5d4d09c661bab0a7a80731fc7f500422a3a9dbdee8f1245ef7e97b066d3c1784` (2 local-path replacements); `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_refusal_run_summary.json` `814426bcc8f7d0808a9173bb7e132bf59f8e9d41d3ce03274c449c7f5414a5e3` → unchanged (no local path); `roberta_question_answering_colab_9c3f4ad_colab-cli-t4_refusal_run_copy.ipynb` `50aa3fc194da48a9199c340da4ff3560ae1c0c10256e01071b77527f12351454` → unchanged (no local path) |
| 2026-10-25 | `08e1cd1` / `2ab5ce3c` (PR #10 head; prose kept true across runs, regenerated at `bc856ae`; downloaded from GitHub at the PR head and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log (1/12–12/12) | Default sample path, no overrides, input unchanged | 165.3 s session wall | **PASSED — one pass, no restart, 0 errors, 12/12 code cells.** Section 1: isolated uv CPython 3.12.12 environment, 47 locked packages, 52 s. Splits 1000 / 200 / 400 (train record `train-0362` dropped by the fit check). Test EM / F1: always-null 0.25 / 0.25, lexical overlap 0.0 / 8.58, frozen 8.0 / 12.38, frozen forced-span 16.75 / 25.28, adapted 16.25 / 25.81 (Δ vs frozen EM +8.25, F1 +13.43; null suppression +12.89, better reading +0.53); best epoch 2 by validation F1, 46.9 s of training; verdicts `improved`, `above`, `within 1 F1`. Prose check (confirming run, notebook not edited): every quoted metric equals this run's output. **Prose mismatch:** the introduction and Section 0 now say the whole notebook takes "about 3–4 minutes" on a Colab T4; this run took 165.3 s (2.8 minutes) of session wall, and the cited 2026-10-25 run of `f8a79e6e` took 169.3 s, so the stated range contains neither. Not exercised: BYOD on a hosted runtime, the Colab upload dialog. Evidence `docs/execution-evidence/2026-10-25-08e1cd1/roberta_question_answering_colab_08e1cd1_colab-cli-t4_default.ipynb` (sha256 `8e041b398339c0ee0881ea5a5fc205c69740b2bbd191fe89ded9776d3d86503f`; table under [Current status](#current-status)). Status stays **Candidate** |
| 2026-10-25 (10:11:25 UTC start) | commit `9f02257` (PR #10 head) / blob `f8a79e6e5f7f` (tier C review fixes, generated at `dbc8959`) | Colab CLI sequential execution (`colab exec -f`, not a browser Run all), fresh Colab Tesla T4 (session `suite-roberta-9f02257-be4a`); isolated environment CPython 3.12.12, 47 locked packages, setup 47 s | Default sample path, every form field at its default | 169.3 s | **PASSED** — 12/12 code cells in order in `exec.log`, one pass, no restart, 0 error outputs, input notebook unchanged; raw questions 10,000 + 1,000, splits 1,000 / 200 / 400, four refusal probes rejected, fit check dropped 1 training record (`train-0362`); always-null EM/F1 0.25 / 0.25, lexical overlap 0.0 / 8.58; frozen test EM 8.0, F1 12.38 (answered 43.5 %), forced span 16.75 / 25.28; 14,177,282 of 124,056,578 parameters trainable, validation F1 14.14 → 32.39 → 32.39, `best_epoch` 2, 50.6 s; adapted EM 16.25, F1 25.81 (delta +8.25 / +13.43; null suppression 12.89, better reading 0.53; within 1 F1 of the forced span); new questions n = 6, EM 16.67, F1 29.76; reload parity 8/8. Every metric equals the `d3db894` run and the numbers the notebook quotes (its quoted wall time, 228.6 s, is that run's; this run took 169.3 s). Evidence `docs/execution-evidence/2026-10-25-9f02257/`: SHA-256 captured → committed: `roberta_question_answering_colab_9f02257_colab-cli-t4_default.ipynb` `8dab23bcfc2c80c2d45b29521052838a15daed2a6489e06432d24529e21a1788` → unchanged (no local path); `exec.log` `bbaffa151fd40bb5b1d8d7da99a821d4b446701151e3530b3fdd7b8da65ee0f5` → `95ab49a1391efa9f819adc7508fe5cad68aa82bc457146bf3abdd1e15958d130` (2 local-path replacements); `run_summary.json` `d527c8995e23059ed7d9cb0ac94eef34cfa6e90d26aa1387a783163253ed749c` → unchanged (no local path) |
| 2026-10-09 (12:12:57 UTC start) | commit `d3db894` / blob `35bae7287f1a` (`NOTEBOOK_SOURCE.repository_revision` `c190f2e`, the source revision the notebook was generated from; `c190f2e..d3db894` is the review-fix commit itself; embedded `module_sha256` `056ce2cad964…`, generator `build_notebook.py/2.2`, `notebook_spec` 2.2) | Colab CLI 0.7.4 sequential execution (`colab exec -f`, not a browser Run all; order from `exec.log`, no execution counts), fresh Colab Tesla T4 VM (session `suite-roberta-d3db894-be4a`), committed blob fetched at the 40-char SHA and Git-blob verified, no repository checkout, clean model cache; kernel Python 3.13.15; isolated `uv` environment Python 3.12.12, 47 locked packages, built in 120 s; torch 2.14.0+cu130, transformers 4.57.6; device `cuda:0`, float32 | default settings only (`USE_BYOD = False`, `SPLIT_SEED = 42`, `ANSWER_MAX_TOKENS = 15`, `EPOCHS = 2`, `LEARNING_RATE = 3e-5`, `BATCH_SIZE = 16`, `TRAINABLE_ENCODER_LAYERS = 2`); 7 snapshot files fetched and verified; AdversarialQA zip fetched and digest-checked | 228.6 s | **One pass, no restart, 0 errors** — 12/12 code cells in order (`exec.log`), 228.6 s wall; code cells 3–5 (the carried `metrics.py`, `pipeline.py`, `samples.py`) print nothing by design. Splits 1,000 / 200 / 400, digests `19021a6f…` / `c2ba4720…` / `3598b03c…`, four refusal probes rejected; fit check dropped `train-0362`; test F1 always-null 0.25, lexical 8.58, frozen 12.38 (exact match 8.0, answered 43.5 %, F1 on answered 27.89), **forced-span frozen 25.28** (exact match 16.75, answered 100 %), adapted 25.81 (exact match 16.25, answered 100 %); `f1_gain_parts` null suppression +12.89, better reading +0.53 (verdict: within 1 F1, not distinguishable without a dispersion estimate); validation F1 14.14 → 32.39 → 32.39, `best_epoch` 2, 46.7 s, `started_from` pinned base; six new questions F1 29.76 `measured-small-sample` (articles shared with the splits: United_Methodist_Church); adapter 56,713,104 B / 34 tensors; reload parity 8/8. Evidence (byte-exact, `-text`): `docs/execution-evidence/2026-10-09-d3db894/` — `exec.log` sha256 `7aace052496c…`, executed notebook `roberta_question_answering_colab_d3db894_colab-cli-t4_output.ipynb` sha256 `c3ea24b24572…`, `run_summary.json` sha256 `42fa202d0438…`. REL12 BYOD not exercised |
| 2026-09-19 | `d1e30a5` / `7d2ba4d1` | Kaggle Tesla T4 (`kurtvalcorza/dimer-nb2-roberta-question-answering` v2; image `torch 2.10.0+cu128` / `transformers 5.0.0` before the pinned install, `torch 2.14.0+cu130` / `transformers 4.57.6` after, Python 3.12.13, `cuda:0`) | Default sample path, `Run all` from a fresh interpreter with an empty Hugging Face cache and no repository checkout (blob SHA-1 verified against GitHub before execution) | 306.0 s | **PASSED** — 11/11 code cells ok (1 restart after install cell); 17 files, 507 MB staged from the Hub into a clean cache; comparison {exact_match: {always_null: 0.25, lexical_overlap: 0, frozen: 8, adapted: 16.25}, f1: {always_null: 0.25, lexical_overlap: 8.58, frozen: 12.38, adapted: 25.81}, answered_rate: {frozen: 43.5, adapted: 100}, delta_vs_frozen: {exact_match: 8.25, f1: 13.43}}; reload parity {identical_answers: 8, of: 8}; run summary and executed notebook archived under `.agent/backups/kaggle-e2e-2026-09-19/out/dimer-nb2-roberta-question-answering/v2/evidence/` in the workspace |
| 2026-09-18 | `45eac74` / `c0686c47` | Local pre-flight harness (Windows, CPython 3.12.10, CPU float32, `torch 2.14.0+cu130` with `CUDA_VISIBLE_DEVICES=-1`, `transformers 4.57.6`) | Default sample path (install skipped, pins pre-installed → three carried modules → inline manifest assert → `stage_missing_files` fetched 0 of 7 entries because the snapshot was pre-staged → `verify_snapshot` 7 files → `from_pretrained` on CPU → `fetch_corpus` served from the pre-staged cache after its digest check → 10,000 + 1,000 questions read, 1,000 / 200 / 400 cut by article over 358 / 5 / 16 articles with `check_split_disjoint` clean and digests `19021a6f…` / `c2ba4720…` / `3598b03c…` → four dataset refusals → fit check dropping `train-0362` only → input manifest + `max_answer_tokens` refusal probe → three authored answers with every sanity check `True` → null + lexical baselines → frozen evaluation → `adapt` → validation + test evaluation → six unseen questions → adapter export → reload parity) | 462.9 s | **PASSED** — 11/11 code cells; always-null 0.25 / 0.25 (one gold `A` normalises to empty), lexical overlap 0.0 / 8.58; frozen test exact-match 8.0 / F1 12.38, answered 43.5 % (17.7 s); `adapt` 14,177,282 of 124,056,578 params, 999 questions, 2 epochs, 410.2 s, validation F1 14.14 → 31.63 → 30.91 (`best_epoch` 1, train loss 3.223 → 2.986); **adapted test exact-match 17.25 / F1 26.49 (Δ +9.25 / +14.11), answered 100 %**; six unseen questions exact-match 16.67 / F1 29.76 `measured-small-sample`, single-pair report `sample-sanity`; adapter 56,713,104 B / 34 tensors, SHA-256 `754fd982…`; reload parity 8/8; six exports written. Pre-flight; hosted clean-runtime run still required |
| 2026-09-14 | `9473216` / `5a73f16cf5cd` (`TASK-INFERENCE`, superseded) | Kaggle CPU (`kurtvalcorza/dimer-nb2-roberta-question-answering` v1) | Default sample path of the inference-only notebook: one synthetic passage and three questions, `stage_missing_files` fetching `model.safetensors` from the Hub, `verify_snapshot`, `answer`, `sample-sanity` report | 233.8 s | **PASSED** — 8/8 code cells, 16 files, 498 MB staged; does not cover the `E2E` blob |
| 2026-10-25 (19:02:52 UTC start) | `1d69831` / `3df5124e` (PR #10 head; historical wording revision; final confirming run; fetched at the full SHA and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log | Default sample path, no overrides, input unchanged; captured executed-notebook SHA-256 `3c71055fe270430033074609c24305de87d5d2f20dd88453e0528f8237b4a68d` equals `run_summary.json` `executed_sha256` | 173.8 s session wall | **PASSED — one pass, no restart, 0 errors, 12/12 code cells.** Section 1: isolated uv CPython 3.12.12 environment, 47 locked packages, 59 s. Splits 1000 / 200 / 400 (train record `train-0362` dropped by the fit check). Test EM / F1: always-null 0.25 / 0.25, lexical overlap 0.0 / 8.58, frozen 8.0 / 12.38 (answered 43.5 %), frozen forced-span 16.75 / 25.28, adapted 16.25 / 25.81 (Δ vs frozen EM +8.25, F1 +13.43; null suppression +12.89, better reading +0.53); validation F1 14.14 → 32.39 → 32.39, best epoch 2, 48.8 s of training; verdicts `improved`, `above`, `within 1 F1`; six new questions EM 16.67 / F1 29.76; adapter 34 tensors, 56,713,104 bytes; reload parity 8/8. Not exercised: BYOD on a hosted runtime (REL12), the Colab upload dialog, the one-block activity, a browser Run all (REL2). Final confirming run under the 2026-10-26 historical-wording ruling (drift recorded under that revision). Evidence `docs/execution-evidence/2026-10-25-1d69831/` — SHA-256 captured → committed: `roberta_question_answering_colab_1d69831_colab-cli-t4_default.ipynb` `3c71055fe270430033074609c24305de87d5d2f20dd88453e0528f8237b4a68d` → unchanged (no local path); `exec.log` `ca8bebe69b22beb13a7d3c8afaedf68fad270f4a093dd4b26e93c3c09f5fc0bf` → `a45fc3e51fd26728a5d7abfb4142337be1f79e4f34cad5ea49d63fdf2c0ff3d0` (2 local-path replacements); `run_summary.json` `9adae478d76bd241d303cdfb1ff9d986790b50ecd5417657463239589fefe5c5` → unchanged (no local path) |
| 2026-10-26 (00:10:37 UTC start) | `108796f` / `75b1dc75` (PR #10 head; final prose pass; confirming run; fetched at the full SHA and blob-verified before the session) | Colab CLI sequential execution, fresh Colab Tesla T4, via the workspace `colab-cli-serial-test-suite`. Not a browser Run all; the CLI records no execution counts, so order is evidenced by its `Executing cell k/N` log | Default sample path, no overrides; input unchanged; captured executed-notebook SHA-256 `c507062a3fe889c6661cccddea3dcdccaf9cdcc65b493d5fdb30489804971f06` equals `run_summary.json` `executed_sha256` | 163.4 s session wall | **PASSED — one pass, no restart, 0 errors, 12/12 code cells.** Isolated environment 47 locked packages, setup 44 s; splits 1000 / 200 / 400 (1 training record dropped by the fit check); baselines always-null EM / F1 0.25 / 0.25, lexical overlap 0.0 / 8.58; frozen EM 8.0 / F1 12.38 (answered 43.5 %), forced span 16.75 / 25.28; validation F1 14.14 → 32.39 → 32.39 (epoch 2 kept), train loss 3.2556 → 2.9811, 48.5 s of fine-tuning; adapted EM 16.25 / F1 25.81 (answered 100 %; `delta_vs_frozen` +8.25 / +13.43; `f1_gain_parts` null suppression 12.89, better reading 0.53); adapter 34 tensors, 56,713,104 bytes; reload parity 8 of 8 identical answers. Not exercised: BYOD on a hosted runtime (REL12), the one-block activity, a browser Run all (REL2). Confirming run of the final prose pass (drift recorded under the 2026-10-26 current status). Evidence `docs/execution-evidence/2026-10-26-108796f/` — SHA-256 captured → committed: `roberta_question_answering_colab_108796f_colab-cli-t4_default.ipynb` `c507062a3fe889c6661cccddea3dcdccaf9cdcc65b493d5fdb30489804971f06` → unchanged (no local path); `exec.log` `8ea504ffabbe8ef8ce48d9f17c3e2d0dadcc6e1dc6a9929b623c183f2b36e247` → `82861ad130ede97387748fa13013dcb5b38029b4b6ea671c84ab445297f318df` (2 local-path replacements); `run_summary.json` `9b2d7feb0d68c3a425f743233c11d63dcf0ee2dfbd7583a0d43fd6aa19418643` → unchanged (no local path) |

### Hosted Colab T4 run of blob `1ddface2` (2026-12-08)

This run executed branch `deps/transformers-5.17` at `2fbf56975f08242907510fc8c8fdca08a594b941` (the transformers 5.17.0 / huggingface-hub 1.32.0 lock; unpushed), notebook `tutorials/roberta_question_answering_colab.ipynb` blob `1ddface2d14d6a24478acf6f53e13980274adc27`, with Colab CLI 0.8.0 (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all`. Because the branch was not pushed, the serial suite was fed the committed bytes from `git cat-file` instead of a GitHub fetch; its Git-blob check passed. `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of the executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-12-07 22:53:21 UTC start, 2026-12-08 in UTC+8). Default settings, no overrides; session `suite-roberta-2fbf569-be4a`; wall 240.2 s (`wall_s`); `code_cells` 12, all logged in order by `exec.log` (`executed_cells` 9: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-12-08-2fbf569/`](execution-evidence/2026-12-08-2fbf569/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'f1': {'always_null': 0.25, 'lexical_overlap': 8.58, 'frozen': 12.38, 'frozen_forced_span': 25.28, 'adapted': 25.81}}
{'answered_rate': {'frozen': 43.5, 'frozen_forced_span': 100.0, 'adapted': 100.0}}
{'delta_vs_frozen': {'exact_match': 8.25, 'f1': 13.43}}
{'new_questions': {'n': 6, 'exact_match': 16.67, 'f1': 29.76, 'verdict': 'measured-small-sample'}, 'single_pair_report_verdict': 'sample-sanity'}
{'reload_parity': {'identical_answers': 8, 'of': 8}, 'reloaded_best_epoch': 2}
```

**Comparison with the 2026-11-03 run of blob `b8f6141a`** (transformers 4.57.6). Every code-cell output line of both executed notebooks was compared with `difflib` after normalising clock times, durations, rates, process ids, isolated-environment hashes, the notebook's source revision, timestamps and RAM/disk figures: 57 lines against 62. Every metric line is identical. The differences are the 5.17.0 change or run-varying values: `locked_packages` 47 → 60 (the new lock); the runtime record's `transformers` 4.57.6 → 5.17.0; a new `Warning: You are sending unauthenticated requests to the HF Hub` line (huggingface-hub 1.x prints the Hub's `X-HF-Warning` response header; 0.36.2 did not); a `Loading weights 199/199` progress bar at the model load and at the adapter reload (transformers 5.x); and the adapter's printed `sha256` prefix (`ef8c9a72…` → `3c92e538…`), which differs between every hosted default run recorded here while the metrics, the 34 tensors and the 56,713,104 bytes stay the same.

**Local-path redaction.** The local run directory in `exec.log` was replaced byte-wise by `<local-run-dir>` before the first commit; the executed notebook and `run_summary.json` hold no local path and are byte copies.

| File (under `docs/execution-evidence/2026-12-08-2fbf569/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_2fbf569_colab-cli-t4.ipynb` | `89595d1b42b924d1c37d3ac96eab587de5c5ec9bd3b7a036f10133d208bc8f4a` | `89595d1b42b924d1c37d3ac96eab587de5c5ec9bd3b7a036f10133d208bc8f4a` (unchanged, no local path) |
| `exec.log` | `93215f8dd2bea4e38646cc01545e49c4848978707cdd138173e907ca6cb16d12` | `140ca6858ba5b3c7ff2d9bbed7cb252fd14a24ac53706e7355870e53ba1e86ff` (2 local-path replacements) |
| `run_summary.json` | `cba9b1e66fe9a5667f4126f683c86ef122b0d085a3840df3cf6fd53e936922af` | `cba9b1e66fe9a5667f4126f683c86ef122b0d085a3840df3cf6fd53e936922af` (unchanged, no local path) |

Not exercised by this run: the scripted DAT20 refusal on this blob, an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; this run closes none of them.

### Hosted Colab T4 runs of blob `b8f6141a` (2026-11-03)

These runs executed `main` at `8700546ad2fb1583378fc2c9b263901ed6089945`, notebook `tutorials/roberta_question_answering_colab.ipynb` blob `b8f6141a252e710bdbd4a2106e9d63daa3ebf89e`, fetched at the 40-character SHA and Git-blob verified, with the Colab CLI (`colab exec -f`) on a fresh Colab Tesla T4 session: sequential CLI execution, not a browser `Run all` (the Colab CLI version is not recorded in `exec.log` or `run_summary.json`). Each `run_summary.json` records `verdict` `PASS`, `exec_exit_code` 0, `input_unchanged` true and `stop_verified` true (the VM was released), and the SHA-256 of each executed notebook equals the summary's `executed_sha256`.

**One pass, no restart, 0 errors** (default path, 2026-11-03 07:08:10 UTC start). Default settings, no overrides; session `suite-roberta-8700546-be4a`; wall 191.7 s (`wall_s`); `code_cells` 12, all logged in order by `exec.log` (`executed_cells` 9: the cells that printed output); 0 errors. Retained evidence: [`execution-evidence/2026-11-03-8700546/`](execution-evidence/2026-11-03-8700546/).

Printed by the default run (verbatim lines from the executed outputs):

```text
{'id': 'new-01', 'question': 'What refers to the parishioners at the UMC?', 'answer': 'clergy and laity', 'gold': ['laity']}
{'id': 'new-02', 'question': 'Who would ultimately decide what individual UMC churches believe and practice in regards to things such as ideology and gender-related tolerance?', 'answer': 'moderate and tolerant denominations', 'gold': ['clergy and laity']}
{'id': 'new-03', 'question': 'Who may be more likely to have female clergy?', 'answer': 'the UMC', 'gold': ['United Church of Christ and the Episcopal Church']}
{'id': 'new-04', 'question': 'Who may be more likely to have homosexual clergy?', 'answer': 'United Church of Christ and the Episcopal Church', 'gold': ['United Church of Christ and the Episcopal Church']}
{'id': 'new-05', 'question': 'In general, Methodist churches are more liberal than evangelical churches when it comes to what issues?', 'answer': 'sexuality', 'gold': ['social justice and Biblical interpretation']}
{'new_questions': {'n': 6, 'exact_match': 16.67, 'f1': 29.76, 'verdict': 'measured-small-sample'}, 'single_pair_report_verdict': 'sample-sanity'}
{'artifact': 'outputs/roberta_question_answering_adapter', 'format': 'org.valcorza.roberta-base-squad2.adapter.v1', 'tensors': 34, 'bytes': 56713104, 'sha256': 'ef8c9a72b6391d9e...'}
{'reload_parity': {'identical_answers': 8, 'of': 8}, 'reloaded_best_epoch': 2}
```

**Refused as designed** (DAT20 refusal record, 2026-11-03 07:12:32 UTC start, blob `b8f6141a`). Overrides, set by `--set` on a copy of the blob: `USE_BYOD` `False` → `True` and `BYOD_PATH` `''` → `'/content/sample_data/california_housing_test.csv'`. The suite cut the run copy right after the refusing cell `roberta_question_answering-16`, dropping 17 cells (5 of them code cells), which reproduces `Run all` stopping at the first error; the cut copy is `run_copy.ipynb`, SHA-256 `0327a51ba249097dfffd182c270e833c922021953764d2b588000d7b616815f0` (Git blob `a2a30009`), equal to the summary's `run_copy_sha256`. Its 7 code cells were logged in order by `exec.log`; the earlier code cells completed without an error output; the refusing cell's only error output has `ename` `IsolatedCellRefusal` and no Python stack trace (its traceback is the single refusal line), and its output holds exactly one `Refused:` line:

```text
Refused: california_housing_test.csv: CSV is missing columns ['answer_start', 'answer_text', 'context', 'id', 'question']; fix the file and run this cell again (the earlier results of this session were removed).
```

This run says nothing about the 17 cut cells, which did not run in it. Session `suite-roberta-8700546-be4a`, wall 115.2 s. Retained evidence: [`execution-evidence/2026-11-03-8700546-refusal/`](execution-evidence/2026-11-03-8700546-refusal/).

**Local-path redaction.** Local paths were replaced byte-wise by `<local-run-dir>` (and the Colab CLI install path by `<colab-cli-tool-dir>/`, where present) before the first commit; each executed notebook and run copy was checked against its `run_summary.json` before any edit.

| File (under `docs/execution-evidence/2026-11-03-8700546/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_8700546_colab-cli-t4_default.ipynb` | `8c86ebd467dc7ed9b8fbc7ea8fd225cc779e037a725ff90d8e6d15034a77141a` | `8c86ebd467dc7ed9b8fbc7ea8fd225cc779e037a725ff90d8e6d15034a77141a` (unchanged, no local path) |
| `exec.log` | `82fbd0589eebc99643b2b37f4fa837cf789c39d44ed737895dbd8ccbdb809150` | `7c7aadd0d17c28feb7ce9fb7f86f1300d974f5e40ec5aeabddc65c2bc9aa5f05` (2 local-path replacements) |
| `run_summary.json` | `60f721d214d4b21d94328185812f434650492b94b4fbe9e8485bfece0c7a7e9d` | `60f721d214d4b21d94328185812f434650492b94b4fbe9e8485bfece0c7a7e9d` (unchanged, no local path) |

| File (under `docs/execution-evidence/2026-11-03-8700546-refusal/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_8700546_colab-cli-t4_refusal.ipynb` | `f49c6144f55e5dfb7c4f2dc13db0e59467f8fbfe05e69b803f3f13688eb27ae5` | `f49c6144f55e5dfb7c4f2dc13db0e59467f8fbfe05e69b803f3f13688eb27ae5` (unchanged, no local path) |
| `exec.log` | `c639dd13c87163f79687ce5545dd957f1326077d0b08e2c1da49b62a603da911` | `9ff864dd825d90034249d39ab6ec0a83cf915a6a41f7671c4dd61de95754a03f` (2 local-path replacements) |
| `run_summary.json` | `a1e1fd27e1e001f5cd4cb387152939fc3a0929176d050aa9228a82073efb1fd2` | `a1e1fd27e1e001f5cd4cb387152939fc3a0929176d050aa9228a82073efb1fd2` (unchanged, no local path) |
| `run_copy.ipynb` | `0327a51ba249097dfffd182c270e833c922021953764d2b588000d7b616815f0` | `0327a51ba249097dfffd182c270e833c922021953764d2b588000d7b616815f0` (unchanged, no local path) |

Not exercised by these runs: an accepted BYOD input (REL12), a browser `Run all` of the interactive journeys (REL2), and every other open gate named in this file; these runs close none of them.

## Current status

**Candidate.** The current blob `1ddface2` (branch `deps/transformers-5.17` at `2fbf569`, the transformers 5.17.0 / huggingface-hub 1.32.0 lock; not yet on `main`) passed its default path on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 12 code cells, exit 0, 0 errors, 240.2 s), and every printed metric equals the 2026-11-03 run of `b8f6141a` under transformers 4.57.6. No DAT20 refusal run was made on this blob. The hosted runs of earlier blobs, including `b8f6141a`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate named in this file.

**Previous blob (2026-11-03; history, REL14).** The blob `b8f6141a` (the current blob on 2026-11-03, `main` at `8700546`, after the 2026-11 lock upgrades; history since the transformers 5.17.0 lock) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-03; 12 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-03; `USE_BYOD=True;BYOD_PATH=/content/sample_data/california_housing_test.csv`: exactly one `Refused:` line at cell `roberta_question_answering-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `148a7360`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate named in this file.

**DAT20 refusal display (2026-10-26).** The blob `148a7360` (the current blob on 2026-10-29; history since the 2026-11 lock upgrades; code commit `949ead3`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback, removes the earlier run's results from the session and this notebook's exports from `outputs/`, and stops Run all at that cell, while genuine failures keep their traceback (NOTEBOOK_SPEC DAT19/DAT20); it is **Candidate**, on 2026-10-29 its default path (12/12 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH='/content/sample_data/california_housing_test.csv'`: exactly one `Refused:` line at cell `roberta_question_answering-16`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI sequential execution, not a browser `Run all`; see "Recorded executions" in `docs/release-verification.md`), and the hosted runs of earlier blobs, including the 2026-10-26 run of `75b1dc75`, are history for it (REL14). The status below is history.

**Status on 2026-10-26 (history, REL14), final prose pass: Candidate, hosted run recorded.** **Code commit `1057431`, notebook commit `c10d378`.** The then-current blob of `tutorials/roberta_question_answering_colab.ipynb` was `75b1dc75115f870d84f403f7845108c0821e52cf`, **Candidate**; that exact blob (PR #10 head `108796f`) passed its confirming hosted run on 2026-10-26: Colab CLI sequential execution on a fresh Colab Tesla T4, one pass, no restart, 0 errors (12/12 code cells, 163.4 s wall; test F1 frozen 12.38 / forced span 25.28 / adapted 25.81; reload parity 8/8). The paths this blob's runs cover: the default path only. Remaining gates: REL12 (a hosted BYOD run, one input accepted and one refused) and REL2 (a browser `Run all`). Runs of earlier blobs are history (REL14). See its row under "Recorded executions". Kurt's 2026-10-26 ruling: fix only the prose rule breaks the final evidence flagged; recorded drift stays recorded, not fixed. Markdown only: the Section 9 intro no longer predicts which part of the gain wins and the Interpretation states the null-suppression reading as what the three named runs showed. The runs of blob `3df5124e` and earlier blobs are history (REL14); the records below are kept.

Evidence files for the 2026-10-26 default run of blob `75b1dc75` (confirming run of the final prose pass), copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-26-108796f/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_108796f_colab-cli-t4_default.ipynb` | `c507062a3fe889c6661cccddea3dcdccaf9cdcc65b493d5fdb30489804971f06` | `c507062a3fe889c6661cccddea3dcdccaf9cdcc65b493d5fdb30489804971f06` (unchanged, no local path) |
| `exec.log` | `8ea504ffabbe8ef8ce48d9f17c3e2d0dadcc6e1dc6a9929b623c183f2b36e247` | `82861ad130ede97387748fa13013dcb5b38029b4b6ea671c84ab445297f318df` (2 local-path replacements) |
| `run_summary.json` | `9b2d7feb0d68c3a425f743233c11d63dcf0ee2dfbd7583a0d43fd6aa19418643` | `9b2d7feb0d68c3a425f743233c11d63dcf0ee2dfbd7583a0d43fd6aa19418643` (unchanged, no local path) |

**Final prose pass: drift record (2026-10-26).** Under Kurt's 2026-10-26 ruling the notebook prose of blob `75b1dc75` is not changed again: a value this run printed that differs from the values the prose attributes to the named earlier runs is recorded here as drift, not fixed. Checked against this run's output: the 1000 / 200 / 400 split with one dropped training record, the four refused contract probes, the drawn pairs, the baselines (always-null 0.25, lexical overlap F1 8.58), the frozen EM 8.0 / F1 12.38 with 43.5 % answered, the forced-span 16.75 / 25.28, the validation F1 path 14.14 → 32.39 with the answered rate at 100 %, the adapted 16.25 / 25.81, the `f1_gain_parts` (12.89 null suppression, 0.53 better reading) and the reload parity 8/8 all equal the values the prose gives for the named runs.

Drift (this run versus the prose's named-run values):

- Prerequisites (md2): the prose gives the named Colab T4 runs of the whole notebook as 228.6 s (blob `35bae728`), 169.3 s (`f8a79e6e`) and 165.3 s (`2ab5ce3c`); this run took 163.4 s, below all three.

Rule check: no expectation range, timing promise, run-status sentence or unlabelled run-derived number was found in the notebook prose.

**Previous blob (2026-10-26, historical wording): Candidate.** The previous notebook `tutorials/roberta_question_answering_colab.ipynb` was blob `3df5124e1cc8d46a26989923fe075bf5f7bd67ba` (code commits `420f126` and `26ba38d`, regenerated in `ad8eede` and `03810db`; markdown only, code cells unchanged). Following the 2026-10-26 ruling that run-derived numbers in the notebook are records, never expectations: the header and prerequisites give the recorded walls of all three Colab T4 runs (228.6 s `35bae728`, 169.3 s `f8a79e6e`, 165.3 s `2ab5ce3c`) in place of "about 3–4 minutes", which excluded two of them; the run-status clause "none of these is a run of this revision" is removed; "the recorded run" now means each of the three runs, which printed the same metrics (EM/F1, baselines, splits, dropped record, reload parity 8/8); Colab's CPU runtime is "an estimate, not a measurement" instead of "unmeasured"; the Section 6 and 7 expectations ("Expect the frozen F1 to be low", "Watch validation F1 roughly double", "It moves") and the interpretation's present-tense claims are stated as what the recorded runs showed (frozen F1 12.38, answered 43.5 %; validation F1 14.14 → 32.39; test F1 25.81), with "this can vary between runs"; the activity answer no longer predicts figures no run recorded. Its hosted run: that exact blob (commit `1d69831`) ran in one pass with no restart and 0 errors on a fresh Colab Tesla T4 on 2026-10-25 (Colab CLI sequential execution, 12/12 code cells, 173.8 s; test F1 frozen 12.38 / forced-span 25.28 / adapted 25.81; reload parity 8/8; see its row under "Recorded executions"). The paths this blob's runs cover: the default path only. Remaining gates: REL12 (a hosted BYOD run) and REL2 (a browser `Run all`). The run of `2ab5ce3c` and every earlier record below are kept as history (REL14).

Evidence files for the 2026-10-25 default run of blob `3df5124e` (final confirming run), copied from the run directory and redacted byte-wise (local run paths replaced by `<local-run-dir>`, the Colab CLI install path by `<colab-cli-tool-dir>`; no JSON re-serialised; the executed notebook's captured hash equals `run_summary.json` `executed_sha256`):

| File (under `docs/execution-evidence/2026-10-25-1d69831/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_1d69831_colab-cli-t4_default.ipynb` | `3c71055fe270430033074609c24305de87d5d2f20dd88453e0528f8237b4a68d` | `3c71055fe270430033074609c24305de87d5d2f20dd88453e0528f8237b4a68d` (unchanged, no local path) |
| `exec.log` | `ca8bebe69b22beb13a7d3c8afaedf68fad270f4a093dd4b26e93c3c09f5fc0bf` | `a45fc3e51fd26728a5d7abfb4142337be1f79e4f34cad5ea49d63fdf2c0ff3d0` (2 local-path replacements) |
| `run_summary.json` | `9adae478d76bd241d303cdfb1ff9d986790b50ecd5417657463239589fefe5c5` | `9adae478d76bd241d303cdfb1ff9d986790b50ecd5417657463239589fefe5c5` (unchanged, no local path) |

**Final confirming run: drift record (2026-10-26).** Under the 2026-10-26 ruling ("historical wording, then stop") the notebook prose is not changed again; a value this run printed that differs from the values the prose attributes to the named earlier runs is recorded here as drift, not fixed. Checked against this run's output: the splits (1,000 / 200 / 400, `train-0362` dropped), the test EM / F1 of all five rows, answered 43.5 %, the gain split +12.89 / +0.53, the validation F1 14.14 → 32.39, the 57 MB adapter and reload parity 8/8 all equal the values the prose gives; the wall (173.8 s) lies between the named runs' 165.3 s and 228.6 s; the CPU-workstation timings are labelled as such and were not compared.

Drift: none — every run-derived value the prose quotes for the named runs was also printed by this run, or the prose labels it as another runtime's record.

Prose statements that break the historical rules themselves (reported, not fixed here; the label "the recorded run" is not one of them: the notebook's how-to-use paragraph defines it as each of the three named Colab T4 runs):

- md27 (Section 9 intro): "On this corpus, which has no unanswerable questions, expect most of the gain to be the first part." A claim about which part wins, written as an expectation rather than as what the named runs showed (rule 2).
- md33 (Interpretation): "**Almost all of that F1 rise is null suppression, not better reading:** the frozen model with the empty answer disabled — no training — scores within about a point of the adapted model" is stated in the present tense as a general finding rather than as what the named runs showed (rule 2); the paragraph opens with the three named blobs, so this is borderline.

**Previous blob (2026-10-25; history).** The previous notebook `tutorials/roberta_question_answering_colab.ipynb` is blob `2ab5ce3c22184a064fddaa1e0d81e0cf6ecc6667` (PR #10 head `08e1cd1`, regenerated at `bc856ae`; markdown only — the wall time made approximate). It passed a Colab CLI sequential execution on a fresh Colab Tesla T4 at `08e1cd1` on 2026-10-25 (12/12 code cells, one pass, no restart, 0 errors, 165.3 s; adapted test F1 25.81 against frozen 12.38, every quoted metric unchanged; first row under "Recorded executions"). One prose number does not hold: the stated "about 3–4 minutes" on a Colab T4 does not contain this run's 165.3 s or the 169.3 s of the `f8a79e6e` run it cites (see the table row). This PR's runs cover the **default path** only. Remaining gates: REL12 (a hosted BYOD run with one accepted and one refused input) and REL2 (a browser run of the interactive journeys). The 2026-10-25 run of the previous blob `f8a79e6e` described next is history (REL14), as is every run of an earlier blob.

Evidence files, redacted byte-wise (the local run directory became `<local-run-dir>`, the Colab CLI install path `<colab-cli-tool-dir>`; no JSON re-serialised):

| File (under `docs/execution-evidence/2026-10-25-08e1cd1/`) | Captured SHA-256 | Committed SHA-256 |
|---|---|---|
| `roberta_question_answering_colab_08e1cd1_colab-cli-t4_default.ipynb` | `8e041b398339c0ee0881ea5a5fc205c69740b2bbd191fe89ded9776d3d86503f` | `8e041b398339c0ee0881ea5a5fc205c69740b2bbd191fe89ded9776d3d86503f` (unchanged, no local path) |
| `exec.log` | `07dd5427107857d54bff1bfafc454cb8b00a9f2e2b165f787fe490140605e5f9` | `9a44935677cafbedefc064fb32556e60420143ebc6d70ac10cdfdd3fa989b5cf` (2 local-path replacements) |
| `run_summary.json` | `c18670b1147fc784c113cb6d324f908a996bfb3f21c90b992baa8f77639a1957` | `c18670b1147fc784c113cb6d324f908a996bfb3f21c90b992baa8f77639a1957` (unchanged, no local path) |

**Previous blob (2026-10-25): Candidate.** The previous notebook `tutorials/roberta_question_answering_colab.ipynb` is blob `f8a79e6e5f7f85d88969f80cf747fcb6fab420ed` (PR #10 head `9f02257`, regenerated from generator commit `dbc8959` for the tier C review findings of row 76). It passed a Colab CLI sequential execution on a fresh Colab Tesla T4 at `9f02257` on 2026-10-25 (12/12 code cells, one pass, no restart, 0 errors, 169.3 s; adapted test F1 25.81 against frozen 12.38; first row under "Recorded executions"). That run covers the **default path** only. Remaining gates: REL12 (a BYOD run, one input accepted and one refused) and REL2 (a browser run of the interactive journeys). Every run of an earlier blob is history for that blob (REL14).

**Earlier blob — Candidate.** The `E2E` notebook blob `7d2ba4d1` (committed at `d1e30a5`) executed top-to-bottom in a clean Kaggle Tesla T4 runtime on 2026-09-19 (11/11 ok, 306.0 s, 17 files, 507 MB fetched from the Hub and digest-verified inside the notebook) with no repository checkout, but it needed **one manual restart after the install cell**. A restart-assisted run does not meet the no-restart gate (RUN10/ENV6), so that record is history, not release evidence; the earlier "Release-grade" label is withdrawn.

### 2026-10-09 review fixes (RQA-M1..M6, RQA-m1..m5)

The Notebook Review Framework v1 review of `d9e0d1c` (`docs/reviews/2026-10-02-notebook-review/`) found six Major and five Minor findings. On top of the cherry-picked 2026-10-05 fleet-sweep commit, the notebook was regenerated by `tools/build_notebook.py` (/2.2) from `tools/notebook_template.py`:

- **RQA-M1:** Section 1 installs nothing into the kernel. It verifies a pinned `uv` 0.12.15 wheel, builds a managed CPython 3.12.12 environment from `tutorials/requirements-colab.lock.txt` (47 hash-locked packages, `--require-hashes --only-binary :all:`) and routes every later cell to a worker there; the `google.colab` stubs in that worker carry a `ModuleSpec` (`tests/test_worker_colab_stubs.py`). Linux x86_64 only.
- **RQA-M2:** `answer`/`evaluate` take `allow_null=False` (the forced-span reading); Section 6 scores the frozen model that way, `qa_metrics` adds `f1_answered`, and Section 8 prints a five-way comparison with `f1_gain_parts` (null suppression vs better reading) and a verdict against the forced-span row. The prose no longer attributes the F1 rise to better reading.
- **RQA-M3:** `adapt()` and `load_artifact()` start from the pinned base (`restore_base`); Section 6 puts the base back before it measures; Sections 8 and 9 refuse to score or export the base as adapted; the Activity's rerun instruction is "Sections 6, 7, 8 and 9".
- **RQA-M4:** the Section 4 refusal probes are built from the first training record with a gold answer, at an offset where its text is not found, and the wrong-offset probe is skipped with a note when no such record exists.
- **RQA-M5:** validation and test are validated with a one-record floor; `split_dataset` refuses a dataset under `min_split_records()` (12) naming its size, and a failed split names every split's size.
- **RQA-M6:** guided layer (from the sweep) plus a Predict → Change → Run → Observe → Explain activity, the forced-span prediction prompt, and troubleshooting entries for the BYOD minimum and the pinned-base guard.
- **RQA-m1..m5:** `BYOD_PATH` (sweep); the always-null prose says 0.25 and why; Section 9 states that its passages are unused but their articles are shared with validation/test (and, under BYOD, that the six are already-scored test records); quality comparisons are verdicts with a printed warning on BYOD; every timing names its environment or is marked as an estimate.

Local checks (pytest, Ruff, the validator, the generator `--check`) are not clean-runtime evidence; the review-fix blob `35bae7287f1a` (commit `d3db894`) completed **one pass with no restart and 0 errors** on a fresh Colab Tesla T4 on 2026-10-09 (Colab CLI sequential execution, 12/12 code cells, 228.6 s; F1 always-null 0.25 / lexical 8.58 / frozen 12.38 / forced-span frozen 25.28 / adapted 25.81 — null suppression +12.89, better reading +0.53; reload parity 8/8) (table above). Status: **Candidate** (REL14) — the hosted BYOD exercise (REL12) has not been run.
