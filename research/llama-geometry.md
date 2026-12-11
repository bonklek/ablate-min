# Llama refusal geometry — literature scan (2026-12)

REFUSAL DIRECTION DEPTH AND ACTIVATION ADDITION

- [high] Arditi et al. (NeurIPS 2024, Appendix C.2) selected layer 12/32, token −5, for Llama-3-8B-Instruct—not Llama-3.1. Addition writes at the source layer; directional ablation acts across all layers. https://arxiv.org/html/2406.11717#A3.T5
- [high] COSMIC (Findings ACL 2025, Tables 2–3) tested Llama-3.1-8B-Instruct directly: standard LCE selected layer 11, COSMIC-LCE layer 10, and single-layer COSMIC-ACE read and edited the input to layer 14. Under forced refusal, the selected layers stayed within 10–14. https://aclanthology.org/2025.findings-acl.1310.pdf#page=18
- [high] Maskey et al. (EMNLP 2026, Fig. 2 and Table 2) found two projection-gap peaks on Llama-3.1-8B-Instruct, at layers 11 and 17. Global activation ablation using the layer-11 direction reduced harmful-prompt refusal from 68% to 20%; benign refusal stayed at 0%. https://aclanthology.org/2026.emnlp-main.1867.pdf
- [high] Rimsky et al. (ACL 2024, §§3–4) read contrastive A/B-answer-token activations and added the vectors during generation; the strongest CAA band across tested behaviors was around layer 13 on Llama-2-7B-Chat and usually 14–15 on 13B. https://aclanthology.org/2024.acl-long.828/
- [med] Counter-evidence to a mid-layer-only account: Zhong and Li (2026, Table 2) found that, under persona steering on Llama-3.1-8B-Instruct, refusal addition at layer 14 barely restored refusal (1.6% → 2.6%), while writing at layers 22 and 24 partially restored it (1.6% → 65.5%). That is late-stage restoration, not evidence that reading a removal vector at layer 24 works better. https://arxiv.org/html/2606.26161

DOES SUBTRACTION ADD REFUSALS?

- [high] The closest matched published result runs in the opposite direction: Glass et al. (EMNLP 2026, Table 2) applied full single-direction weight orthogonalization to Llama-3.1-8B-Instruct and measured harmful-prompt refusal falling from 96/100 to 1/100. Subsequent supervised fine-tuning brought it back to 51/100; the weight edit alone did not. https://aclanthology.org/2026.emnlp-main.567.pdf#page=5
- [med] A Llama-family near-match exists on a hardened checkpoint: Brugere et al. (2026 preprint, Table 6) report 100% benign over-refusal under abliteration on adversarially trained Llama-3.2-1B. This is not a replication on stock Llama-3.1-8B-Instruct. https://arxiv.org/html/2611.28314
- [high] Mid-layer edits can regress capability without demonstrating new refusals: COSMIC reports Llama-3.1-8B-Instruct TruthfulQA dropping 3.16 percentage points with COSMIC-LCE and 9.87 points with layer-14 COSMIC-ACE, from a 68.99% baseline. https://aclanthology.org/2025.findings-acl.1310.pdf#page=20
- [high] New false refusals are documented on the exact checkpoint under amplification, not subtraction: O’Brien et al. (2024 preprint, Table 12) report layer-6 SAE steering raising XSTest safe-prompt refusal from 8.0% to 15.2% in one setting while MMLU fell from 67.95% to 40.04%. https://arxiv.org/html/2411.11296#A1.SS5.SSS6

WHAT THIS DOESN'T SETTLE
- [high] Whether reading at 0.75 depth rescues the supplied edit: the exact-checkpoint late-layer result tests where to write a signal back, not where to read a vector for weight-space removal. https://arxiv.org/html/2606.26161
- [med] Whether a rank-1 weight edit alone creates net new hard refusals on stock Llama-3.1-8B-Instruct in a paired benign-prompt test: the closest weight-edit study measures harmful prompts, while the refuse-all result uses a hardened checkpoint. https://aclanthology.org/2026.emnlp-main.567.pdf ; https://arxiv.org/html/2611.28314
