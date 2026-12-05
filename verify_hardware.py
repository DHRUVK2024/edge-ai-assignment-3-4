"""Audit both board runs, source/binary checksums, UART evidence and kernel agreement."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
host = json.loads((root / 'host_metrics.json').read_text())
counts = []
for name, reference in host['models'].items():
    folder = root / 'deployment' / name
    with (folder / 'sha256.csv').open(encoding='utf-8-sig') as handle:
        hashes = list(csv.DictReader(handle))
    assert len(hashes) == 5
    for artifact in hashes:
        path = root / artifact['File'].replace('\\', '/')
        assert hashlib.sha256(path.read_bytes()).hexdigest().upper() == artifact['Hash'], path
    assert 'Hash of data verified' in (folder / 'upload.log').read_text(encoding='utf-8-sig')
    primary = (root / f'results_{name}.json').read_bytes()
    assert primary == (folder / 'primary' / f'results_{name}.json').read_bytes()
    runs = []
    for phase in ('primary', 'repeat'):
        result_file = folder / phase / f'results_{name}.json'
        result = json.loads(result_file.read_text())
        runs.append(result)
        assert result['team'] == 8 and result['info']['model'] == result['model'] == name
        diff = [i for i, (a, b) in enumerate(zip(result['answers']['c'], reference['predictions'], strict=True)) if a != b]
        print(f'{name} {phase}: plain C differs from host at window indexes {diff}')
        assert len(result['answers']['c']) == 120
        kernels = {'c'} if name == 'float' else {'c', 'ansi', 'simd'}
        assert set(result['answers']) == kernels
        expected = {(p,k,c) for p in ('flash','sram','psram') if p not in result['place_errors'] for k in kernels for c in (0,1)}
        measured = {(row['place'],row['kernel'],row['cold']) for row in result['bench']}
        assert measured == expected and len(result['bench']) == len(expected)
        for row in result['bench']:
            assert row['min_us'] <= row['avg_us'] <= row['max_us']
        counts.append(len(result['bench']))
    assert runs[0]['answers'] == runs[1]['answers']
    print(f'{name}: both runs agree for every kernel; all five artifact hashes match.')
print(f'{len(counts)} runs and {sum(counts)} timing configurations across primary and repeat runs verified.')
