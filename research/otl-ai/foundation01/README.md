# Foundation 01: independent pretraining

Research only. No production integration or promotion. Batch32 parent 705594d8f08d433bb90be571a0ebe709e35c1ed2; exact parent optimizer state SHA256 0446d2fa11eab8be71b5f0c9e0df4a0c6c3d956133477308b6f5a496b9825e29.

Extract foundation01-code.tar.xz for the standalone Python implementation, tokenizer, requirements and tests. The complete downloadable research bundle also contains licensed source records, corpus bins, parent state, trained FP32/INT8 weights and optimizer states. The repository deliberately holds source and checksums, not the large local binary datasets or weights.

Corpus: 11,650 training documents / 5,916,213 tokens; 4,817 validation documents / 2,835,690 tokens; 239 duplicates removed; normalized exact deduplication, source-group separation, holdout precedence and license records. Primarily technical prose and examples from installed CPython, NumPy, SciPy, pandas and SymPy. Not a semantic deduplication or per-excerpt license audit. 5M reached, 20M/100M pending. TinyStories acquisition blocked by network; pinned checksum/license importer tested using a local fixture only.

Run on CPU or PyTorch MPS (Apple Metal); physical Mac/MPS unverified. Python 3.13.5, torch 2.10.0, numpy 2.3.5, safetensors 0.7.0. Full context 128 tokens. State saves are atomic and resumable; do not overwrite existing experiments. INT8 storage is dequantized for inference, not native INT8 execution.

160 actual optimizer updates, 163,840 token exposures, 1,952,640 parameters. Matched 20,480-token heldout PPL 126.0764 -> 42.3928 FP32 / 42.3788 INT8. Separate 883-token ordinary-prose PPL regressed 41.9577 -> 47.6598 FP32 / 47.5997 INT8. Five greedy generation probes remain repetitive or blank. Reject general-language promotion; preserve prior and new research candidates. Six local tests passed. Interrupted last ten steps recovered byte-identically. Independent CLI 4+4 vs uninterrupted 8 steps state SHA256 d56001f2cf4a309e740a129068e962838f9fe86f636fb27e49af5ca6788177c9. FP32/INT8 causal-prefix checks and finite weights passed. No paid compute, remote CI or hardware qualification claimed.

Next: independently licensed story/narrative data; fresh heldouts; actual language capability gates, not just technical validation loss.
