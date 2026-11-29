# AGI Counts: corpus-grounded lexical and relation experiment

This separate research checkpoint adds learned distributional matching to the Counts relation reader; it is not a general chatbot or a full AGI Counts release. The resolver only considers a finite target vocabulary and seven trained relations, preserving verbatim evidence and abstaining on missing or conflicting paths. Learned sparse classifiers extract relation roles; software walks the graph. The separate slot binder emits a typed plan, not executable code.

## Run

Node 22, no external services. From this directory:

    node infer.cjs ask synthetic-demo.txt "Who is the instructor of Laren?"
    node infer.cjs ask synthetic-demo.txt "What is the headquarters of the instructor of Laren?"

See scores.json for results. These are independent Dot benchmarks, not Muse's separate graduation battery. The original legacy lexical fixture is partly ambiguous, so it is scored separately. On a new small diagnostic, the old character-pattern model made three incorrect predictions; requiring a learned whole-word/stem anchor or a confident corpus match eliminated those in a follow-up without changing the 464 non-lexical legacy results. That diagnostic was used to discover the gate, so this is not an independent precision estimate. Reading arbitrary prose and open-ended code generation remain unsolved.

## Refit the corpus lexical component

The training-only stream was 4,615,964,021 bytes, 743,386,090 ASCII words. The source was the public dataset [FineWeb-Edu 1B](https://huggingface.co/datasets/krisbailey/fineweb-edu-1B/tree/0d54725bf4807500ea20cfb9e8310dfc60af781c), labeled ODC-BY. The raw web corpus and frozen evaluation prompts are not included. Public availability does not establish that every raw row is free of personal data or secrets. No private logs or user material were used in this lexical checkpoint. The synthetic smoke-test passage is included.

    c++ -O3 -std=c++17 contexts.cpp -o contexts
    ./contexts vocab.txt /path/to/pinned-training-only-full.bin context.tsv
    python3 induce.py
    python3 compact.py

The exact training stream SHA-256 is 519308bc25e066046a1bcfd69981a30bfe89e6eca3542a5730eebb16619a4096. The context-statistics SHA-256 is 8579d3f86b7216362a0013c21c9c43a0843ef6fcc86b0d7ca4216e671fbbb12a. Scan ±4 words, apply smoothed positive PMI, normalize, and penalize excess local co-occurrence. Leave-one-lemma-out calibration accepted 2/40 and rejected the rest without a wrong acceptance. This is evidence of low coverage, not broad synonym induction. JSON checkpoints have no executable deserialization.

## Files

- relation-model.json, bind-model.json, lexical-checkpoint.json: callable checkpoints.
- relations.js, binding.js, lexical.js and infer.cjs: the actual model and local entry point.
- contexts.cpp, induce.py, compact.py and vocab.txt: corpus-statistics training.
- scores.json: all aggregate measurements; SHA256SUMS: integrity manifest.
