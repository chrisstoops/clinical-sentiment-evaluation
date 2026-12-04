# Clinical Sentiment Analysis: What Accuracy Hides

This project evaluates how sentiment models interpret synthetic clinical notes, with particular attention to clinical negation such as "blood cultures are negative" and "patient denies chest pain."

The central question: **What can headline accuracy hide, and can targeted fine-tuning address the failure modes underneath it?**

![Project infographic comparing zero-shot, binary, and fine-tuned clinical sentiment models](images/IMG_0386.png)

## Project design

The dataset contains 1,500 fully synthetic clinical notes with no real patient data: 500 positive, 500 negative, and 500 neutral.

The seeded generator creates discharge summaries, progress notes, ED notes, and psychiatric notes. Positive notes deliberately include clinical negation traps, where negative-sounding language actually communicates reassuring information.

Sentiment is defined as:

- **Positive:** improvement, stability, or reassuring findings
- **Negative:** deterioration, unresolved concerns, or adverse findings
- **Neutral:** clinical information without a clearly favorable or unfavorable direction

This is an experimental labeling scheme, not a validated clinical sentiment standard.

## Experiment 1: Zero-shot 3-class RoBERTa

The first experiment tested a general-purpose 3-class RoBERTa sentiment model on all 1,500 notes.

**Accuracy: 85.4%**  
**Macro F1: 0.850**

| Class | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Positive | 1.000 | 0.592 | 0.744 |
| Negative | 1.000 | 0.970 | 0.985 |
| Neutral | 0.695 | 1.000 | 0.820 |

![Experiment 1 zero-shot 3-class RoBERTa confusion matrix showing 204 positive notes classified as neutral](images/IMG_0388.jpeg)

**What accuracy hid:** positive recall was only **59.2%**. The model classified 204 of 500 positive notes as neutral.

None of the positive notes were classified as negative. The primary failure mode was not reversing clinical meaning, but **hedging positive clinical language into neutral**.

## Experiment 2: Binary DistilBERT

The second experiment removed the neutral option by evaluating a binary DistilBERT model on the 1,000 positive and negative notes.

| Metric | 3-class RoBERTa | Binary DistilBERT |
| --- | ---: | ---: |
| Accuracy | 0.781 | **0.921** |
| Positive recall | 0.592 | **0.844** |
| Negative recall | 0.970 | **0.998** |
| Positive → negative | 0 | **78 of 500** |

![Results: where the 500 positive notes landed under each model, and per-class recall for both models](images/results_chart.png)

**The failure mode changed.**

When the model could no longer choose neutral, 78 of 500 positive notes were classified as negative.

Those incorrect predictions had a mean confidence of **0.819**, showing that confidence alone did not reliably flag the errors.

## Experiment 3: Fine-tuning

The final experiment tested whether targeted fine-tuning could address the failure mode identified in the earlier experiments.

The 3-class RoBERTa model was fine-tuned on the 1,500 synthetic notes and evaluated against the unchanged zero-shot model on a **fresh 300-note test set** containing 100 positive, 100 negative, and 100 neutral notes.

The fresh test set contained new label-bearing sentences and negation traps not used in training.

| Metric | Zero-shot | Fine-tuned |
| --- | ---: | ---: |
| Accuracy | 0.827 | **1.000** |
| Macro F1 | 0.822 | **1.000** |
| Negation-trap accuracy (n=138) | 0.638 | **1.000** |

The zero-shot model again classified positive notes as neutral, missing 45 of 100.

After fine-tuning, **all 300 fresh test notes were classified correctly**, including all 138 negation-trap notes.

### The important caveat

The fresh test set came from the same synthetic generator family as the training data.

The result therefore demonstrates strong **same-distribution generalization**, not validated performance on real clinical text.

## What the experiments revealed

1. **Headline accuracy can hide important failure modes.**
2. **The confusion matrix showed where the zero-shot model struggled:** positive clinical language was frequently interpreted as neutral.
3. **Model design changed the failure mode:** removing neutral caused some positive notes to be classified as negative.
4. **Confidence did not reliably identify incorrect predictions.**
5. **Fine-tuning corrected the observed failure mode on fresh, same-distribution synthetic data.**

## Limitations

- All notes are synthetic. No real patient data is used.
- Sentiment labels use an experimental definition rather than a validated clinical standard.
- The dataset is intentionally balanced.
- The binary model has no neutral class.
- Fine-tuning was evaluated on fresh data from the same synthetic generator family.
- These results do not establish performance or safety on real clinical documentation.

## Reproduce

Run:

1. `notebooks/01_generate_synthetic_notes.ipynb`
2. `notebooks/02_sentiment_evaluation.ipynb`
3. `notebooks/03_model_comparison.ipynb`
4. `notebooks/04_fine_tuning_experiment.ipynb`

Included outputs:

- `data/sentiment_predictions.csv`
- `data/model_comparison.csv`
- `data/fresh_test_notes.csv`
- `data/fine_tuning_predictions.csv`

The fine-tuned model weights are not stored in the repository. Running notebook 04 regenerates the model.