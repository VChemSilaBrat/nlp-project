# Calibrated encoder — Kaggle result

Submission **59540736** completed on 2026-12-08 with **public balanced accuracy 0.352 (35.20%)**. One competition submission was made. The [submitted notebook](https://www.kaggle.com/code/bebra3222/name-that-llm-calibrated-gpu-20261208?scriptVersionId=379803180) is version 1, source session `379803180`.

The predictor averages the same ten frozen RoBERTa refits and their inner-validation calibrators used in the local result: mean CV balanced accuracy 36.8544%, pooled 36.8583%. The Kaggle number is the public hidden-test score; these CV numbers describe the separate local protocol.

The [private asset dataset](https://www.kaggle.com/datasets/bebra3222/nlp-calibrated-roberta-assets-20261208) is version 1, bundle `5bdfa0908cea3228`. The notebook ran offline on Tesla T4 in FP16. Eight synthetic cases agreed with the CPU reference on every predicted class; maximum probability difference was `0.00015977`. The CPU preflight also passed. Kaggle then reran the submitted version against its hidden test.

Files here preserve the notebook, launch metadata, asset manifest, deployment checks and [submission identity/result](submission.json). See [reproduction commands](../../docs/kaggle-submission.md). All 46 local tests passed; the fresh bundle rebuild reproduced the uploaded manifest exactly and matched original CPU probabilities with zero discrepancy.
