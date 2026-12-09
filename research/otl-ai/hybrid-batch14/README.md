# Batch 14 offline hybrid (research only)

Run `python hybrid.py --train`, then `python -m unittest -v test_hybrid` and `python hybrid.py --benchmark`. Synthetic example documents only; not production documentation. No production integration, paid service, or external model call. INT8 storage is dequantized. The learned intent router is distinct from the exact integer parser and extractive renderer. Do not deploy.
