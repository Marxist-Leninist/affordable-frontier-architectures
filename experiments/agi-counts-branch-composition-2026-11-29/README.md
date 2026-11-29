# Counts code composition: branching dataflow pilot

Counts binds named intermediates and ranks typed AST productions using word and bigram counts. It can synthesize two branches from an original input, reduce each branch, and combine their results. The reviewed Python AST primitives came from 27 unary descriptions and six binary demonstrations. No complete five-stage program was included when fitting the counts. The generic graph and grammar are designed, not learned; this is not an unrestricted Python coder or a claim of success on the earlier Round 8 tasks.

On 64 fresh generated tasks (new operation combinations and literals under a shared clause schema), the model's CLI emitted a new program for every task. All passed all 12 independent inputs; replay and the linear-only control solved 0/64. The linear control has no graph wiring by design. The model declined all five malformed or unsupported controls. Exact generated fixtures are kept held out; aggregate outcomes and hashes are in scores.json. New clause styles, loops, imports, and unfamiliar primitives were not validated.

To inspect the emitted code without running it:

    python3 branch_model.py < example-request.json

The runtime loads training-checkpoint.json. The code definitions are limited to the reviewed, vendored synthetic lessons, not loaded from checkpoint strings or the prompt. No service credentials, tool output or personal data are included. Existing clone contents are untouched.
