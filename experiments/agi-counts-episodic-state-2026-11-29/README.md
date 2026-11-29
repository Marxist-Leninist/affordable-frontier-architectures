# AGI Counts: episodic memory architecture pilot

This is an experimental internal state model, not the live general chat decoder. An encoder learns from hashed word/position counts which relation and direction to write. A trainable recurrent tensor holds the resulting weights. Learned read heads propagate belief over two latent steps. The write gate was fitted by backpropagation, rather than a rule that chooses the latest line. Unallocated endpoint probability represents lack of support; there is no separate canned-answer router in the scored model.

## Results

Equal-weight mean of six balanced categories on 720 fresh synthetic dialogues with unseen role pair combinations, changed names, and reworded cues:

1. Full recurrent state: 702/720 (97.5%).
2. No learned overwrite: 579/720 (80.4%).
3. One read step only: 428/720 (59.4%).
4. State disabled: 240/720 (33.3%).

The test has explicit entity positions and one or two read cues. It includes older contradictory statements, two-hop transfer, and missing/unrelated evidence. The full model emitted zero wrong entities, with 18 over-abstentions. On a separate longer stress test, it scored 116/120 with 256 turns, despite fitting on 10-turn episodes. Long tests use the same synthetic vocabulary and a fixed 12-entity budget, not unstructured free chat.

    python3 infer.py < example.json

The example selects Cedar through a corrected acquaintance link. NumPy and CPU PyTorch are required; the small NPZ stores numeric weights only and is opened with pickle disabled. Running core.py refits from the synthetic training generator, without overwriting the released weights. Held-out fixture seeds/phrasing are excluded. Aggregates and file hashes ship here. No conversation logs, personally identifying training data or live service secrets are included.

## Separate browser learner

online-count-learning.js implements the separate local-update experiment used by the opt-in Wikipedia feature in Counts Chat. The browser learns from an explicitly selected public source using hashed conditional next-token counts. It supplies no network, source documents, or chat transcript to inference. It succeeded on 45/48 paraphrases of 16 newly taught synthetic facts, and abstained on all eight unsupported probes. This is not evidence of unrestricted language competence. Its weights are tab-local, trained only after a click, and reset with the chat.
