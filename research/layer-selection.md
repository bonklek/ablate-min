# Layer-selection precedents — literature scan (2026-12)

AUTOMATIC LAYER SELECTION

- [HIGH] Arditi et al. (2024), Appendix C — Automatically selects the extraction layer and token position by testing candidate refusal directions on validation prompts; the score comes from intervention effects on output logits, not from activation separability alone. https://arxiv.org/html/2406.11717#A3
- [HIGH] ACTOR (ICML 2025), Algorithm 1 — Takes the argmax of per-layer silhouette scores for harmful versus safe activations, then extracts a mean-difference refusal direction at that layer for targeted fine-tuning. This is a direct precedent for a separability-based selector. https://arxiv.org/html/2507.04250#alg1
- [HIGH] COSMIC (Findings of ACL 2025), §§3.3–3.4 — Uses the 10% of layers with lowest harmful–harmless activation cosine as its evaluation band, then selects the extraction layer and token by scoring how candidate interventions change activations; the evaluation band is not itself the extraction band. https://aclanthology.org/2025.findings-acl.1310/
- [HIGH] LayerNavigator (NeurIPS 2025), §3 — Ranks mean-difference steering layers using projected class separability plus cosine agreement of individual contrast displacements with their layer mean, without a steering sweep; its experiments are on persona traits, not refusal. https://www.proceedings.com/content/085/085713-3383open.pdf
- [MED] HARC (2026 preprint), §4.1 — Automatically selects layers for safety fine-tuning from a cosine score that rewards harm/refusal separation and prompt/response agreement for each concept; it does not compare refusal vectors at adjacent layers. https://arxiv.org/html/2607.00572#S4.SS1

WHAT THE DEPTH PLOTS MEASURE

- [HIGH] Wang et al. (2025), Figs. 5 and 7 — Compares a fixed source-language refusal vector with target-language mean-difference vectors across layers and token positions within each model; figure captions report peaks near layer 12 for Llama-3.1-8B-Instruct and layers 15–19 for Qwen2.5-7B-Instruct. https://arxiv.org/html/2505.17306#S6.F5 ; https://arxiv.org/html/2505.17306#A1.F7
- [MED] What Gets Lost in the Mix (2026 preprint), Fig. 2 and App. B.2 — Compares English vs. multilingual-blend refusal vectors at the same layer: mean mid-band cosine is 0.66 for Llama-3.1-8B and 0.72 for Qwen2.5-7B, with alignment dropping in the final layers. https://arxiv.org/html/2612.02865#S5.F2 ; https://arxiv.org/html/2612.02865#A2.F7

COUNTER-EVIDENCE: A GEOMETRIC PEAK NEED NOT BE THE BEST EDIT SITE

- [HIGH] COSMIC (2025), Table 2 and Appendix E — Many selected edit layers lie where harmful and harmless mean activations are nearly parallel; the authors also document late-layer cosine false positives on Llama-3.1-70B. https://arxiv.org/html/2506.00085#A4.T2 ; https://arxiv.org/html/2506.00085#A5
- [MED] What Gets Lost in the Mix (2026 preprint), §5 — Low cosine favored the blend-derived steering direction on Qwen but the English-derived direction on Llama; better geometric agreement did not consistently predict which direction steered better. https://arxiv.org/html/2612.02865#S5

WHAT THIS DOESN'T SETTLE

- [MED] Whether same-contrast refusal vectors rotate faster with depth in Llama or Qwen: I found fixed-reference cross-layer plots and same-layer cross-contrast plots, but no matched adjacent-layer cosine curve or all-layer-pairs matrix for both models using the same contrast and token position. https://arxiv.org/html/2505.17306#S6.F5 ; https://arxiv.org/html/2612.02865#S5.F2
- [HIGH] Whether an activation-only selector picks the best extraction depth for the project’s permanent weight edit, or whether layer-local vectors outperform a single shared vector: the cited selectors use different interventions and do not test that comparison. https://aclanthology.org/2025.findings-acl.1310/ ; https://www.proceedings.com/content/085/085713-3383open.pdf
