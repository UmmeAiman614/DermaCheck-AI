# Testing

## 1. How to run

```bash
python scripts/run_tests.py           # full suite
python scripts/run_tests.py -k llm    # subset
python -m pytest tests -q             # equivalent
```

Environment used for the recorded run: Python 3.13.12, TensorFlow 2.22.0 (CPU),
Streamlit 1.68.0, scikit-learn 1.9.1, NumPy 2.5.5, Pandas 3.1.2, 8 CPU cores,
no GPU. **No network access is required by the test suite**; the provider tests
use a fake HTTP session.

## 2. Recorded result

```
91 passed, 1 skipped in 64.66s
```

The skip is `test_real_model_predicts_valid_label_if_available`, which requires
a trained model at `models/final/dermacheck_mobilenetv2.keras`. The model was
not trained in the build environment (image download did not complete), so the
test skips rather than fabricates a result.

## 3. Requirement-to-test map

| Requirement | Test file | Representative tests |
|---|---|---|
| FR1 upload JPG/PNG ≤ 5 MB | `test_image_validation.py` | valid JPEG/PNG, ten valid images, oversized file, unsupported extension/MIME |
| FR2 six validation cases | `test_image_validation.py` | empty, extension, size, corrupt, too small, blank; plus wrong signature and truncated PNG |
| FR3 seven-class consistency | `test_preprocessing.py`, `test_llm_validation.py` | distribution covers all labels; seven fact sheets match `LABEL_ORDER` |
| FR4 grouped split, no leakage | `test_splitting.py` | lesion-disjoint split, reproducible, rare classes present, injected leak raises |
| FR5 real CNN prediction | `test_model.py`, `test_integration.py` | output shape/softmax, save/load, real-model smoke test (skip if absent) |
| FR6 uncertainty handling | `test_uncertainty.py`, `test_integration.py` | τ selection window, untuned default, uncertain result has no explanation |
| FR7 strict LLM validation | `test_llm_validation.py`, `test_fallback.py` | malformed JSON, unknown fact, paraphrase, unsupported number, diagnosis/treatment rejection, retry then fallback |
| FR8 privacy | `test_privacy.py`, `test_integration.py` | no image data in prompts, filename scrubbing, session clearing, disabled debug encoder |
| Prompt/provider behaviour | `test_provider.py` | success parsing, timeout, 429, 5xx, JSON-mode fallback, text-only guard |
| End-to-end pipeline | `test_integration.py` | confident → explanation, uncertain → abstain, no image leakage, missing model error |

## 4. Test design notes

- **No fabricated model.** Pipeline tests use a clearly named `FakePredictor`
  that returns controlled probabilities. The only real-model test skips when the
  artefact is absent.
- **No real API calls.** `FakeSession` returns canned HTTP responses, including
  timeout, 429, 500 and JSON-mode rejection. This tests the client contract, not
  a provider's content.
- **Static fallback is validated.** Every category's fallback is passed through
  the same validator used in production; a fact-sheet regression fails tests.
- **Privacy is asserted structurally.** `assert_no_image_data` inspects the full
  prompt payload for bytes, data URLs and `.jpg/.png` references.
- **Leakage test injects a fault.** The split test deliberately moves one image
  of a lesion into another partition and asserts the leakage check raises.

## 5. Coverage gaps (known and intentional)

- No live LLM provider test (no credentials). Offline guard benchmark:
  `scripts/evaluate_llm.py` → 21/21 decisions correct on synthetic vectors.
- No browser/UI automation. UI copy and state transitions are reviewed manually;
  the app is launched with `streamlit run app.py`.
- No clinical validation, no user study, no deployment test.
- No performance claims on real images because no model exists yet.

## 6. Manual checks performed

- `streamlit run app.py` starts and every page renders; with no model the
  Analyse page shows the explicit model-unavailable message.
- The seven fact sheets parse; the static fallback validates for all seven.
- The real metadata yields 10,015 images / 7,470 lesions and a zero-overlap
  split.
- `scripts/performance_test.py` measures upload validation and static fallback;
  CNN latency is reported as `null` until a model exists.

## 7. Adding tests

- Put shared fixtures in `tests/conftest.py`.
- Never commit real patient images; use synthetic images or public HAM10000
  files kept outside Git.
- Tests must not require network, API keys, or a trained model unless they skip
  cleanly.
