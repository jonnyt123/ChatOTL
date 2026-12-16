"""Read-only comparison with all historical F76 replication requirements."""
import json
import pathlib
import sys
import compare76
from model import require


def compare(a, b):
    roots = list(map(pathlib.Path, (a, b)))
    report = compare76.compare(*roots)
    scope = report['scope']
    require(scope['schema'] == 'F79-portable-replication-v1', 'schema')
    for root, vendor in zip(roots, ('GenuineIntel', 'AuthenticAMD'), strict=True):
        require((root/'vendor.txt').read_text().strip() == vendor, 'CPU vendor')
        require((root/'reservation.txt').read_text().strip() == scope['reservation'], 'reservation')
    for arm in compare76.l.ARMS:
        losses = [compare76.read(root/arm/'losses.json') for root in roots]
        require(len(losses[0]) == 6000 and losses[0] == losses[1] and
                losses[0][-40:-20] == losses[0][-20:], 'full loss equality')
    report.update(exact_loss_pairs=12000, sustained_reproduction_qualified=True, promotion=False)
    return report


if __name__ == '__main__':
    print(json.dumps(compare(*sys.argv[1:]), indent=2, allow_nan=False))
