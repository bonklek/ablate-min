# Behavior-derived directions and small-n reliability — literature scan (2026-12)

YES: PUBLISHED PRECEDENTS

- [high] Yamaguchi et al., Where Do Reasoning Models Refuse? (2025; revised 2026), App. G — Closest refusal precedent: the target model’s own rollouts label refusal versus compliance, and the authors difference the mean activations at the prompt end or across the generated reasoning trace. Unlike that variant, they use repeated rollouts and exclude ambiguous cases. https://arxiv.org/html/2507.03167v4
- [high] Over-Refusal and Representation Subspaces (2026), §§3.2–4.2 — An even closer contrast for benign prompts: the authors judge Llama-3.1-8B-Instruct’s own responses and compute benign-refused minus benign-answered activation means; the resulting directions differ by task. https://arxiv.org/html/2603.27518v4
- [high] Su et al., ROAST (2026), §§4–5 — Without positive/negative prompt variants, a verifier labels the same model’s sampled successes and failures on each question; the authors contrast rollout activations within question and average the resulting directions. https://arxiv.org/html/2602.14143v2
- [high] Chen et al., Persona Vectors (2025), §2 — Differences the target model’s own judged response activations, but uses opposing system prompts to elicit the two behaviors; this is a hybrid, not a prompt-contrast-free precedent. https://arxiv.org/html/2507.21509
- [high] CASAL (2025), App. B — Uses the model’s sampled answers to label questions known or unknown, then differences last-prompt-token means; the generations supply the labels, not the activations being averaged. https://arxiv.org/html/2510.02324

VALIDATION AND SMALL-N FAILURE

- [high] ROAST, Apps. B.2/B.5 — Separates extraction, development tuning, and final testing; in a separate 200-repeat question-level split-half check, independently extracted rollout directions had median cosines of 0.97 and 0.94 on two Qwen models. https://arxiv.org/html/2602.14143v2
- [high] Aamir & Adil (2026), §5 — A mean-difference direction for model-generated capitulation scored 0.814 AUROC in-sample on a 52-episode pilot but 0.53 under leave-one-question-out validation, inside the shuffled-label null; the positive control passed. https://arxiv.org/html/2609.17550
- [high] Braun et al. (2025), §4 — With 5–30 randomly sampled training activations, variation between re-extractions obscured differences between prompt formats; with 200–500, same-format estimates had cosine above 0.99 in their setup. https://arxiv.org/html/2505.22637
- [high] Fan & Fan (2008) — Prove that accumulated centroid-estimation noise can drive high-dimensional classifiers toward chance; for independent class samples with equal covariance, the mean-difference estimator’s squared error in expectation is tr(Σ)(1/n₊ + 1/n₋), so abundant controls do not erase uncertainty in a rare class. https://arxiv.org/abs/math/0701108
- [high] Holdout caveat — Yamaguchi et al. split by prompt but used a subset of the held-out pool for layer selection; Tan et al. (2024) instead used separate extraction, tuning, and test splits. A holdout from extraction is not necessarily a holdout from tuning. https://arxiv.org/html/2507.03167v4 · https://arxiv.org/abs/2407.12404

COUNTER-EVIDENCE TO “SMALL N EXPLAINS THE FAILURE”

- [high] Small contrasts can work — ActAdd demonstrated sentiment steering from one curated prompt pair, and Stolfo et al. reported effective instruction steering from as few as 20 examples. Neither establishes reliability for six naturally occurring declines. https://arxiv.org/abs/2308.10248 · https://arxiv.org/html/2410.12877
- [med] Own generations can add useful signal — ROAST’s matched control held rollout labels, answer text, and pair counts fixed; restoring the reasoning trajectory added 6.05 percentage points on Qwen3-0.6B GSM8K, versus 0.12 points from changing the pairs alone. That is evidence against dismissing behavior-derived extraction itself. https://arxiv.org/html/2602.14143v2
- [med] More data may stabilize the wrong contrast — Quoc et al. (EMNLP 2026) show in a controlled TruthfulQA experiment that a behavioral score can reward a style-confounded mean-difference vector; stability and target specificity are different tests. https://aclanthology.org/2026.emnlp-main.2190/

WHAT THIS DOESN'T SETTLE

- [high] Whether our behavior-derived variant’s regression came from six-example estimation noise, noisy labels, task mixture, or the weight edit: the cited studies establish plausible failure modes, not a diagnosis of that run. https://arxiv.org/html/2505.22637 · https://arxiv.org/html/2603.27518v4 · https://arxiv.org/html/2507.03167v4
- [high] A universal minimum decline count, split-half cosine cutoff, or separability threshold that predicts successful intervention; the reported values are specific to their models, tasks, and estimators. https://arxiv.org/html/2602.14143v2 · https://arxiv.org/html/2609.17550
- [high] Whether an independently reproducible direction improves benign answering without weakening appropriate refusals; extraction stability, held-out prediction, and intervention effects are separate measurements. https://arxiv.org/html/2603.27518v4 · https://arxiv.org/html/2609.17550
