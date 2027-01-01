# isoperimetric-dialogue

A working implementation of an isoperimetric dialogue-state control law.

This code is an independent implementation written to test whether the
proposal actually runs. Nothing here is presented as a theorem; the
original proposal itself is a conceptual one.

## What it does

Long conversations get "stuck": the same cluster of ideas circles while
everything else drops away. The proposal turns that intuition into a number.

1. Embed the recent utterances and build a **Semantic Proximity Graph**:
   edge weight = ReLU(cosine similarity), sparsified by mutual k-NN.
2. Compute the **Fiedler value** λ₁ of the graph Laplacian.
3. The **Cheeger inequality** (λ₁/2 ≤ h(G) ≤ √(2λ₁)) converts λ₁ into a
   certified bound on how isolated the dialogue graph is.
4. Control law:
   - **RED** — λ₁ = 0: the graph is disconnected. Forced reinitialization:
     keep only the largest connected component (intentional forgetting).
   - **YELLOW** — 0 < λ₁ ≤ θ: inject an ε-orthogonal concept.
   - **GREEN** — λ₁ > θ: no intervention; h(G) ≥ λ₁/2 > 0 is guaranteed.

## Run

```
pip install numpy
python iso_monitor.py
```

The demo feeds two dialogues: one that keeps connecting topic to topic,
and one split into two clusters that never meet. The stuck dialogue drives
λ₁ to 0 and triggers RED reinitialization, as the control law prescribes.

## Honest limits

Stated plainly, as the original proposal states its own:

- **θ is uncalibrated.** The article leaves the YELLOW/GREEN threshold
  undefined. The value in the code is a placeholder, not a finding.
- **The default embedder is a toy.** Character n-gram TF-IDF measures
  surface overlap, not meaning. With it, small windows trigger RED more
  often than a real sentence embedder would. Swap in a real embedding
  model via the `embedder` argument before drawing conclusions.
- **Cost is O(n³)** in window size (dense eigendecomposition), as the
  article notes.
- **Meta-freeze is unsolved** — here and in the original. The detector is
  itself a fixed procedure; if its own geometry is stuck, nothing in the
  system notices. The article flags this as a Gödel-like open problem.
- Whether reinitialization actually *helps* a conversation is an
  empirical question this repo does not answer yet. The code shows the
  mechanism runs; it does not show the mechanism works.

## Files

- `iso_monitor.py` — SPG construction, Fiedler value, Cheeger bounds,
  the RED/YELLOW/GREEN monitor, and the demo.

## License

Implementation: UrushiHono.
