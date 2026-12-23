# OTL Nano52 — multi-author evaluation-panel candidate

## Purpose

Nano52 prepares an alternative post-freeze evaluation panel for the immutable OTL Nano v1.0 step-492640 candidate. It does not train or modify a checkpoint, calculate model scores, select a model, or change the frozen Nano50 artifacts.

The existing Nano50 panel contains passages from ten editions by one author. Nano52 broadens the candidate source base to ten distinct works by ten different authors, reducing author-specific dependence in a general language-prediction diagnostic.

## Candidate source inventory

The workflow acquires the original English text editions from Project Gutenberg and retains each raw source and landing-page metadata with SHA-256 hashes.

| Project Gutenberg ID | Work | Author | First publication | Author death |
|---:|---|---|---:|---:|
| 55 | The Wonderful Wizard of Oz | L. Frank Baum | 1900 | 1919 |
| 113 | The Secret Garden | Frances Hodgson Burnett | 1911 | 1924 |
| 45 | Anne of Green Gables | L. M. Montgomery | 1908 | 1942 |
| 514 | Little Women | Louisa May Alcott | 1868 | 1888 |
| 289 | The Wind in the Willows | Kenneth Grahame | 1908 | 1932 |
| 1874 | The Railway Children | E. Nesbit | 1906 | 1924 |
| 1661 | The Adventures of Sherlock Holmes | Arthur Conan Doyle | 1892 | 1930 |
| 215 | The Call of the Wild | Jack London | 1903 | 1916 |
| 271 | Black Beauty | Anna Sewell | 1877 | 1878 |
| 236 | The Jungle Book | Rudyard Kipling | 1894 | 1936 |

The workflow verifies the Gutenberg entry's title, author surname, recorded death year and U.S. public-domain notice before acquiring the text. These checks are source-integrity checks, not a legal determination.

## Corpus and leakage controls

The script:
- extracts prose-only passage candidates from the original text, excluding Gutenberg header/footer boilerplate;
- keeps passages between 65 and 240 normalized words and hashes both original and normalized text;
- checks candidate text against the pinned TinyStories train and validation corpora, excluding the known source record;
- checks the previously quarantined source panel;
- checks prior Foundation45/47/48 model evaluation material;
- adds the retained 705 residual official records and all 100 prior rehearsal prompts, 300 completions, and paired prompt/completion records;
- records the cross-panel comparison counts separately so later reviewers can reproduce exactly which candidate pools were screened;
- uses the existing exact-passage and five-token-shingle near-duplicate scanner;
- selects 512 candidates with deterministic round-robin selection across the ten source works, without model scoring.

The retained manifest must state exactly zero training admission, zero final-evaluation admission, no scores, no parameter updates, pending independent review, and blocked promotion.

## Copyright / provenance boundary

Project Gutenberg's notice is U.S.-only. U.S. Copyright Office guidance says qualifying works published before January 1, 1931 are in the U.S. public domain as of 2026. Canada's Copyright Act section 6 generally applies life of the author plus 70 years after the end of the death year. These dates make the works stronger candidates for a Canadian/U.S. review than the previous Burgess-only panel, whose author died in 1965. They do not certify every edition or every territory.

The independent review must still check first-publication history, author attribution, any co-authors, edition-specific changes, annotations, introductions, illustrations and other third-party material. The evaluation panel uses text-only source files, not illustrations. No training admission or public distribution is authorized by the date screen.

## Acceptance and next gate

The expected output is 512 unique passages, with 51 or 52 selected from each of the ten works. Automated leakage screening and hash verification must pass. The next step is a human review of rights, source history, author independence, passage quality, and residual overlap. Only after approval may Nano52 be adapted into a distinct 512-document language-prediction suite and a new narrative/generation test panel. Any final test must remain unseen by training, validation, selection, prompt authoring and all developers.

No Nano v1.0 checkpoint update, retraining, decoding retuning, production routing, or release change is performed here.
