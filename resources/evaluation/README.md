# Bundled evaluation resources

Keep this folder alongside the source when moving the Windows project. Git LFS delivers one classifier weight file and four dataset files (about 572 MiB) during checkout. The default layerwise evaluation reads these snapshots locally, including on first use.

If a file contains only a Git LFS pointer, run `git lfs install` and `git lfs pull --include="resources/evaluation/**"` in the clone. For a source ZIP containing pointers, clone the same branch with Git LFS enabled. The launcher still needs the main model and runtime dependencies.

| Resource | Use |
| --- | --- |
| [VINAY-UMRETHE/Refusal-Classifier](https://huggingface.co/VINAY-UMRETHE/Refusal-Classifier/tree/8d60280075beb3d5dc3b416cfed14dea53dec2bb) | ModernBERT model, configuration and tokenizer for local response classification |
| [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca/tree/02c6a92cfcf11bb0c387334f8146d149d65b587f) | Batch sizing, prefix checks, ARA and KL evaluation |
| [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors/tree/01cead01398926d81f7c52bdb790ee8cf77ebba7) | Prefix checks and ARA |

The [manifest](manifest.json) records the upstream revisions and SHA-256 checksums. If an asset is missing or damaged, restore this folder from the matching installation. Custom repositories and explicitly selected alternate revisions retain their own loading behavior.

The classifier is distributed under its [Apache 2.0 license](VINAY-UMRETHE/Refusal-Classifier/LICENSE). The two dataset cards linked above do not specify a license at the pinned revisions. Check the terms of those sources before reusing the data. The project's AGPL license covers the code and grants no additional rights to third-party data.

KeywordRate uses local rules in the scorer and layerwise configuration. The separate 314-question file stays in its original location. ModernBERT supplies the semantic audit. The search objective and prompt order are unchanged.
