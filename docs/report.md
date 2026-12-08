# DermaCheck AI: An Educational Dermatoscopic Lesion Classifier with Uncertainty Handling and Validated Language Explanations

**Eman Fatima (4660-FOC/BSSE/F23-A), Aafia Malik (4669-FOC/BSSE/F23-A)**
Department of Software Engineering, International Islamic University Islamabad, Pakistan
Course: CS-451 Artificial Intelligence, Final Semester Project (Track B), Fall 2026
Instructor: Dr. Ahmad Mustafa

---

## Abstract

This paper reports the design, implementation and honest evaluation status of
DermaCheck AI, a student project that classifies dermatoscopic skin-lesion
images into the seven HAM10000 categories and explains the predicted category in
plain language. A MobileNetV2 transfer-learning model is trained under a
lesion-grouped, two-stage split (7,153/1,431/1,431 images) that provably prevents
lesion leakage. A validation-selected uncertainty threshold makes the system
abstain when its top softmax score is low, and a constrained language-model
pipeline explains confident categories using only approved fact-sheet content.
Every explanation must satisfy a strict JSON schema, quote approved facts
verbatim, avoid unsupported numbers, diagnosis and treatment language, and
include an educational limitation and professional-assessment reminder; invalid
output is retried once and then replaced by a validated static explanation.
Privacy controls keep uploads in memory and exclude images from language-model
requests. The implementation passes 91 automated tests (1 skipped because no
trained model artefact exists in the build environment) and demonstrates zero
lesion overlap on the real 10,015-image metadata. The full image corpus did not
finish downloading in the constrained build environment, so no model accuracy is
reported and the application displays an explicit "model unavailable" state
instead of fabricating predictions. Likewise, live LLM behaviour and user
testing remain pending. The contribution is therefore a reproducible,
safety-oriented system and protocol, not a clinical result.

**Index Terms**—skin lesion classification, HAM10000, MobileNetV2, uncertainty,
selective prediction, large language models, output validation, responsible AI.

---

## I. Introduction

Dermatoscopic image analysis is a well-studied application of convolutional
neural networks (CNNs) [4], and public datasets such as HAM10000 have made
reproducible coursework possible [1]. At the same time, large language models
(LLMs) can produce fluent but unsupported medical statements [9], [10]. A
student project that simply connects a classifier to an LLM would demonstrate
neither reliable modelling nor safe communication.

DermaCheck AI addresses a narrower question: can a small, reproducible CNN
classify the seven HAM10000 categories well enough to support *education*, while
an LLM explains only the predicted category under strict grounding and safety
constraints? The project deliberately separates three risks:

1. **Data leakage** from multiple images per lesion.
2. **Overconfident output** from uncalibrated softmax scores.
3. **Unsafe language** from an unconstrained generative model.

The contributions are: (i) a lesion-grouped, stratified, two-stage split with an
executable leakage assertion; (ii) an uncertainty abstention rule fixed before
validation tuning; (iii) a provider-independent LLM pipeline with strict schema,
fact and numeric grounding, and a validated static fallback; (iv) a privacy
design in which images never enter logs or LLM requests; and (v) an honest
evaluation record that distinguishes implemented, tested and still-pending work.

## II. Related Work

**Skin lesion classification.** Esteva *et al.* demonstrated dermatologist-level
classification on clinical images [4]. HAM10000 provided 10,015 dermatoscopic
images with metadata and lesion identifiers [1], and the ISIC challenges
standardised large-scale lesion analysis [5]. HAM10000 is imbalanced and contains
multiple images per lesion, which makes naive image-level splitting optimistic.

**Transfer learning.** MobileNetV2 uses inverted residual blocks and linear
bottlenecks to obtain a compact network suitable for CPU inference [3]. ImageNet
pretraining followed by head training and selective fine-tuning is a standard
low-resource recipe.

**Uncertainty and selective prediction.** A classifier can abstain when its
confidence is below a threshold, trading coverage for accuracy [6]. Modern
networks are often poorly calibrated [7], so raw softmax values are not
probabilities; we therefore call them "model scores". Softmax thresholds are not
reliable out-of-distribution detectors [8], a limitation we state explicitly.

**LLM safety.** Foundation models carry broad risks [9] and can encode clinical
knowledge while still producing unsupported claims [10]. Constraining the model
to approved content and validating its output is a pragmatic mitigation for a
course project, not a guarantee of truth.

**Responsible AI.** Technical and ethical safeguards must be designed together;
principles alone are insufficient [11], and health algorithms can encode bias
[12]. Our design makes scope, uncertainty and fallback visible rather than
implying clinical authority.

## III. Dataset

HAM10000 (Harvard Dataverse, DOI 10.7910/DVN/DBW86T, version 4.0) contains
10,015 dermatoscopic images from 7,470 lesions [1]. The record is licensed
**CC BY-NC 4.0**; this project uses it for non-commercial coursework with
attribution. The metadata has eight fields (`lesion_id, image_id, dx, dx_type,
age, sex, localization, dataset`). Cleaning found zero duplicate image IDs, zero
unknown diagnoses, zero missing lesion IDs and 57 missing ages; all 10,015 rows
were retained. Age is descriptive only and is not a model input.

Table I shows the class distribution computed from the downloaded metadata.

**TABLE I — HAM10000 distribution (real metadata)**

| Category | Images | Lesions |
|---|---:|---:|
| AKIEC | 327 | 228 |
| BCC | 514 | 327 |
| BKL | 1,099 | 727 |
| DF | 115 | 73 |
| MEL | 1,113 | 614 |
| NV | 6,705 | 5,403 |
| VASC | 142 | 98 |
| **Total** | **10,015** | **7,470** |

The imbalance (NV ≈ 67%) motivates class-weighted loss and macro-F1 reporting.
The mean number of images per lesion is 1.341 (maximum 6), so grouping is
essential.

## IV. Methodology

### A. Splitting

The split is produced once and frozen. Stage 1 applies
`StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` grouped by
`lesion_id` and stratified by label; fold 0 becomes test. Stage 2 applies
`StratifiedGroupKFold(n_splits=6, ...)` to the remainder; fold 0 becomes
validation. The result is 7,153 training, 1,431 validation and 1,431 test images
(5,336/1,067/1,067 lesions), with every class present in every partition. The
pipeline asserts that the intersection of lesion sets is empty and that every
image is assigned exactly once. Patient identifiers are unavailable, so
patient-level leakage cannot be excluded.

### B. Preprocessing and model

Images are converted to RGB, resized to 224×224 and scaled with
`mobilenet_v2.preprocess_input` to [-1, 1]. Training uses random horizontal and
vertical flips, rotation ±0.05 and brightness ±0.08; validation and test are
deterministic.

The base is ImageNet-pretrained MobileNetV2 [3], initially frozen, followed by
global average pooling, dropout 0.3 and a seven-way softmax. Stage 1 trains the
head with Adam at 1e-3 for up to 8 epochs; stage 2 unfreezes the top 30 base
layers with BatchNorm frozen and Adam at 1e-4 for up to 6 epochs. Class-weighted
categorical cross-entropy addresses imbalance. Checkpointing and early stopping
monitor validation macro-F1; `TerminateOnNaN` guards numerical failure. Seeds
are fixed at 42, but bit-for-bit reproducibility is not guaranteed on CPU.

### C. Uncertainty

Candidate thresholds are the observed validation top scores. A candidate is
eligible if coverage ≥ 0.85 and selective error ≤ 0.25. The highest eligible
threshold is chosen; if none is eligible, the best candidate meeting coverage is
recorded with `constraint_met = false`. If no threshold exists, τ = 0.50 is
labelled an untuned default. The test partition is never used to choose τ. When
the top score is below τ, the UI shows an uncertain result, gives no
category-specific explanation and recommends professional assessment.

### D. Language explanation

For a confident result, the request contains only the category, model score and
the approved fact sheet. The prompt is versioned
(`dermacheck-explain-v1.0.0`), uses temperature 0, a 6 s timeout, at most 700
output tokens and JSON mode where supported. The response must contain exactly
`summary`, `key_facts`, `limits` and `see_a_professional`. Each key fact must
reference an existing `fact_id` and reproduce its approved text; narrative
fields may not contain numbers absent from the fact sheet (the model score is
allowed), URLs, diagnostic statements, treatment/dosage language or unapproved
drug names. The limitation and professional reminder are mandatory. Invalid
output is retried once, then discarded; the validated static explanation is
shown and labelled as a fallback. Without an API key the static path is used
immediately, so the application remains functional.

### E. Privacy

Uploads are processed in memory. The app does not save images, log image content
or include images, filenames or lesion metadata in LLM requests. Filenames are
replaced by digest labels before logging, and session state can be cleared. The
app cannot control hosting or provider retention policies and says so in the UI.

## V. Implementation

The system is implemented in Python 3.13 with TensorFlow/Keras 2.22 (CPU) [14],
scikit-learn [13], Pandas, NumPy and Streamlit. Configuration is centralised in
`config/config.py`. The repository separates data, model, LLM and application
layers, and every generated artefact is written under `evaluation/` or
`models/`. Training and evaluation are reproducible through `scripts/`.
The LLM client is provider-independent and speaks the OpenAI-compatible Chat
Completions API; credentials are supplied via environment variables.

## VI. Evaluation and Results

### A. What was completed

- The real metadata was downloaded, cleaned and summarised (Table I).
- The two-stage split was executed on all 10,015 images: 7,153/1,431/1,431 with
  **zero lesion overlap** and all seven classes present in each partition.
- The automated suite recorded **91 passed, 1 skipped** in 64.66 s. The skip is
  the real-model integration test, which requires a trained artefact.
- The LLM guard was benchmarked offline on 21 pre-registered cases (7 valid, 14
  adversarial): **21/21 decisions correct**, and the expected error code was
  produced in **14/14** rejection cases. These are synthetic validator vectors,
  not live LLM generations.
- Upload validation and static explanation latency were measured on synthetic
  in-memory images: median 149.3 ms (p95 180.0 ms, n = 5) and median 3.1 ms
  (p95 13.5 ms, n = 7), respectively, on an 8-core CPU. These are engineering
  timings, not clinical performance.

### B. What is pending

**TABLE II — Model results (pending)**

| Metric | Validation | Test |
|---|---|---|
| Accuracy | — | — |
| Macro-F1 | — | — |
| MEL recall | — | — |
| Baseline macro-F1 | — | — |
| Coverage at τ | — | — |
| Selective error at τ | — | — |

No values are entered because the HAM10000 image archives did not finish
downloading in the build environment (≈400 MB of 2.7 GB at the last check), so
training and evaluation were not run. The application raises `ModelUnavailable`
and displays instructions instead of predicting. This is intentional: fabricated
or placeholder metrics would invalidate the project.

Live LLM evaluation is also pending: no API credentials were available. The
offline benchmark measures the validator, not provider behaviour, latency or
cost. User testing and deployment were not performed; a blank protocol and
template are provided.

### C. Discussion

The completed work supports three claims. First, lesion grouping is not cosmetic:
2,545 lesions contribute more than one image, and an image-level split would
leak identity. Second, a schema-and-grounding validator can reliably reject the
adversarial patterns it was designed for; all 14 adversarial vectors were
rejected for the expected reason. Third, a static fallback makes the application
usable and safe-by-default without an API key.

The work does **not** support claims about diagnostic accuracy, calibration,
fairness, live LLM quality or usability. Those require the missing experiments.

## VII. Limitations

The dataset is from two collection sites and its skin-type coverage is
incomplete, so external validity is unknown. Patient-level leakage cannot be
excluded. Softmax scores are not calibrated probabilities and a threshold is not
a validated OOD detector. The LLM validator cannot prove free text true, and
live provider behaviour is untested. No model was trained in this environment,
so all accuracy claims are deferred. No clinician reviewed outputs, no user study
was run and no deployment exists. Full details are in `docs/limitations.md`.

## VIII. Conclusion and Future Work

DermaCheck AI delivers a complete, tested, reproducible *system* for
lesion-grouped classification, uncertainty-aware abstention and grounded
language explanations, together with an explicit record of what remains
unfinished. The immediate next step is to finish the image download, train the
frozen recipe, evaluate validation only, select τ, and then perform the single
final test evaluation. After that, live LLM evaluation with a real provider,
clinician review of explanations, user testing with the provided protocol and a
fairness analysis across available metadata subgroups are required before any
real-world claim could be considered.

## References

[1] P. Tschandl, C. Rosendahl, and H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions," *Scientific Data*, vol. 5, Art. no. 180161, 2018, doi: 10.1038/sdata.2018.161.

[2] P. Tschandl *et al.*, "Human–computer collaboration for skin cancer recognition," *Nature Medicine*, vol. 26, no. 8, pp. 1229–1234, 2020, doi: 10.1038/s41591-020-0942-0.

[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474.

[4] A. Esteva *et al.*, "Dermatologist-level classification of skin cancer with deep neural networks," *Nature*, vol. 542, no. 7639, pp. 115–118, 2017, doi: 10.1038/nature21056.

[5] N. C. F. Codella *et al.*, "Skin lesion analysis toward melanoma detection: A challenge at the 2017 International Symposium on Biomedical Imaging (ISBI), hosted by the International Skin Imaging Collaboration (ISIC)," in *Proc. IEEE 15th Int. Symp. Biomedical Imaging (ISBI)*, 2018, pp. 168–172, doi: 10.1109/ISBI.2018.8363547.

[6] Y. Geifman and R. El-Yaniv, "Selective classification for deep neural networks," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017, pp. 4878–4887.

[7] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. Int. Conf. Machine Learning (ICML)*, 2017, pp. 1321–1330.

[8] D. Hendrycks and K. Gimpel, "A baseline for detecting misclassified and out-of-distribution examples in neural networks," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2017.

[9] R. Bommasani *et al.*, "On the opportunities and risks of foundation models," arXiv:2108.07258, 2021.

[10] K. Singhal *et al.*, "Large language models encode clinical knowledge," *Nature*, vol. 620, no. 7973, pp. 172–180, 2023, doi: 10.1038/s41586-023-06291-2.

[11] B. Mittelstadt, "Principles alone cannot guarantee ethical AI," *Nature Machine Intelligence*, vol. 1, no. 11, pp. 501–507, 2019, doi: 10.1038/s42256-019-0114-4.

[12] Z. Obermeyer, B. Powers, C. Vogeli, and S. Mullainathan, "Dissecting racial bias in an algorithm used to manage the health of populations," *Science*, vol. 366, no. 6464, pp. 447–453, 2019, doi: 10.1126/science.aax2342.

[13] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[14] M. Abadi *et al.*, "TensorFlow: A system for large-scale machine learning," in *Proc. 12th USENIX Symp. Operating Systems Design and Implementation (OSDI)*, 2016, pp. 265–283.

[15] World Health Organization, "Radiation: Ultraviolet (UV) radiation," 2022. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/ultraviolet-radiation

[16] National Cancer Institute, "Skin cancer," 2024. [Online]. Available: https://www.cancer.gov/types/skin
