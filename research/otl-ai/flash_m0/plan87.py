"""Rehearse pinned F86 examples in a new order with matched batches per seed."""
import random
from corpus86 import c,load

SEEDS = {'a':87031,'b':87067}
MODES = ('mild','guarded')


def schedule(seed):
    rng = random.Random(SEEDS[seed])
    groups,low,high,aux = pools = [list(range(1200)),list(range(12000)),
                                  list(range(12000,16800)),list(range(20400,25520))]
    for pool in pools:
        rng.shuffle(pool)
    return [list(range(16800+3*g,16803+3*g))+low[i*7:i*7+7]+high[i*4:i*4+4]+aux[i*2:i*2+2]
            for i,g in enumerate(groups)]
