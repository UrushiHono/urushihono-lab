# insight-tunneling

A minimal working simulator of the Insight Tunneling Equation (ITE)
framework: stagnation detection, a surrender phase that raises the
effective temperature, barrier crossing, and cooling.

This code is an independent minimal implementation. It shows the
mechanism runs on a toy landscape; it does not validate the framework's
claims about real AI systems.

## Mechanism

Langevin dynamics on an asymmetric double well. Plain dynamics at low
temperature never crosses the barrier. A stagnation detector watches a
sliding window; on stagnation, the **Surrender Module** raises the
effective temperature and holds it (the phase-transition window), then
**Inverse Modulation** cools the system back down. During the hot burst
the trajectory crosses the barrier — the tunnel event.

Demo result (seed fixed): plain run ends in the shallow well
(V ≈ 0.294, never crosses); ITE detects stagnation at step 249 and
crosses at step 665.

## Honest limits

- Toy 1-D landscape. Nothing here measures "insight" in a real model.
- The detector has no goal vector: it cannot distinguish a bad local
  minimum from the global one, so bursts also fire at the optimum and
  can eject the trajectory. The source papers flag the same open
  problem (the goal vector v* is out of scope).
- The third proposed module, the Semantic Noise Injector, is only
  represented by the temperature noise itself; giving noise *semantic*
  direction is left open, as in the original.

## Run

```
pip install numpy
python ite.py
```
