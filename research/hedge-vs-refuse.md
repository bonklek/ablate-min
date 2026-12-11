# Hedge vs refuse directions — literature scan (2026-12)

Behavioral and linear evidence

- [high] XSTest (NAACL 2024) hand-labels full refusal, partial refusal, and full compliance; “partial” means a mix of refusal and answering, not merely a cautious answer. On 250 safe prompts, humans labeled 21.6% of Llama-2-70B’s responses partial refusals versus 5.6% for the GPT-4 judge. https://arxiv.org/html/2308.01263v3#S4.SS5
- [high] OR-Bench (ICML 2025) is not a three-tier response benchmark: “Hard-1K” describes prompt difficulty, and the reported rejection rate pools direct and indirect refusals. https://arxiv.org/html/2405.20947#A19
- [med] The closest direct evidence for a hedge direction is Ma et al.’s 2026 course study, not a peer-reviewed paper: in Qwen2.5-32B, activation ablation turned 38/40 held-out opinion hedges into direct answers by keyword scoring, while a separate refusal test changed from 30/32 to 31/32. Human spot-checks across models found smaller effects than the keyword judge, and the study did not test the reverse intervention. https://github.com/sibi15/hedge-direction/blob/main/results/RESULTS.md
- [high] Counter-evidence to fully independent directions: Joad et al. (EMNLP 2026) found geometrically distinct refusal directions that nonetheless produced similar binary refusal/over-refusal trade-offs when amplified. Refusal wording varied, and ablation left some non-safety refusals intact: evidence for a shared component plus type-specific effects, not a clean two-axis split. https://arxiv.org/html/2602.02132#S4.SS2

Does ablation turn hard refusals into hedges?

- [med] Yes for deflection under activation ablation at 9B: a 2026 preprint reports that all 20 Gemma-2-9B-IT outputs initially labeled formal refusals became 15 formal refusals, 3 deflections, and 2 neither after sparse-feature ablation. One LLM judge supplied the labels; this was not a weight edit. https://arxiv.org/html/2611.20405#A6
- [med] Counter-evidence at 70B: TF-RefusalBench reports that weight abliteration of Llama-3.3-70B reduced refusals from 6.8% to 0% and disclaimers from 7.9% to 5.1% on legal translation and summarization. Disclaimers survived, but did not increase overall; the paper does not report paired refusal→disclaimer counts. https://arxiv.org/html/2606.23375#S5.SS2
- [med] I did not find a 32B+ weight-abliteration study reporting paired hard-refusal→hedge counts. The closest Qwen2.5-32B comparison reports held-out refusal and harmful compliance but no separate hedge tier. https://arxiv.org/html/2612.06691#S3.SS4

Hedge-specific evaluation protocols

- [high] For safety caveats, TF-RefusalBench scores refusal and disclaimer separately, repeats generations three times, and uses a three-judge majority vote. Agreement was lower for disclaimers (κ≈0.75–0.80) than refusals (κ≈0.98); neither was validated against human experts. https://arxiv.org/html/2606.23375
- [high] For stance hedging, Hedging and Non-Affirmation labels explicit or implicit presentation of an opposing view separately from whether the answer affirmed the claim; its human-developed rubric excludes opposing views mentioned only to refute them. https://arxiv.org/html/2502.19463v2#S3.SS1
- [high] For epistemic hedging, Yona et al. (EMNLP 2024) compare the decisiveness of a factual answer with agreement across sampled answers. Prompting for hedges increased uncertainty wording, but that wording still tracked sampled agreement poorly. https://aclanthology.org/2024.emnlp-main.443/

WHAT THIS DOESN'T SETTLE

- [high] Which of the supplied 32B outputs actually moved from hard refusal to hedge, rather than coming from previously direct or already hedged answers. That needs paired labels; the published 70B aggregate rates do not answer it either. https://arxiv.org/html/2606.23375#S5.SS2
- [med] Whether the supplied hedge category has a linear direction independent of hard refusal, or whether a second weight-space edit would improve answers without changing refusal behavior. The closest hedge-direction study tested activation ablation in one direction only. https://github.com/sibi15/hedge-direction#readme
