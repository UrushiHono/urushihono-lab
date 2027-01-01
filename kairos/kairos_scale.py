# kairos/kairos_scale.py
import kairos_fork as k
k.CAL = range(7100, 8060)
k.EVAL = range(8100, 8164)
assert len(k.CAL) == 960
assert set(k.CAL).isdisjoint(k.EVAL)
if __name__ == "__main__":
    k.main()
