"""Validate board results and generate Tasks 6–9 comparison tables."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PLACES = ('flash', 'sram', 'psram')


def write_table(name, rows):
    if not rows:
        return
    with (ROOT / name).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def check_run(data, host, model, kernels):
    assert data['team'] == host['team'] == 8
    assert data['model'] == data['info']['model'] == model
    assert data['info']['weight_bits'] == {'float': 32, 'ptq8': 8, 'ptq2': 2, 'qat2': 2}[model]
    assert data['info']['psram_size'] > 0
    assert set(data['answers']) == set(data['accuracy']) == set(kernels)
    assert data['info']['kernels'].split(',') == list(kernels)
    assert len(data['scores']) == host['test_windows'] == 120
    for kernel in kernels:
        answers = data['answers'][kernel]
        assert all(0 <= label < len(host['gestures']) for label in answers)
        correct = sum(a == b for a, b in zip(answers, host['labels'], strict=True))
        assert data['accuracy'][kernel] == round(correct / host['test_windows'], 4)


def main():
    host = json.loads((ROOT / 'host_metrics.json').read_text())
    agreements, placements, timings, verdict = [], [], [], []
    for model, reference in host['models'].items():
        source = ROOT / f'results_{model}.json'
        if not source.exists():
            print(f'{model}: pending primary board results')
            continue
        primary = json.loads(source.read_text())
        rep = ROOT / 'deployment' / model / 'repeat' / source.name
        runs = {'primary': primary}
        if rep.exists():
            runs['repeat'] = json.loads(rep.read_text())
        else:
            print(f'{model}: pending repeat run')
        kernels = ('c',) if model == 'float' else ('c', 'ansi', 'simd')
        for run, data in runs.items():
            check_run(data, host, model, kernels)
            info = data['info']
            for kernel in kernels:
                predictions = data['answers'][kernel]
                agreements.append(dict(model=model, run=run, kernel=kernel, windows=len(predictions),
                    model_bytes=info['model_bytes'], sram_free=info['sram_free'],
                    sram_largest=info['sram_largest'], psram_size=info['psram_size'],
                    accuracy=data['accuracy'][kernel], host_agreement=sum(a == b for a, b in
                        zip(predictions, reference['predictions'], strict=True)),
                    c_agreement=sum(a == b for a, b in zip(predictions, data['answers']['c'], strict=True))))
            lookup = {(b['place'], b['kernel'], b['cold']): b for b in data['bench']}
            for place in PLACES:
                for kernel in kernels:
                    for cold in (0, 1):
                        key = (place, kernel, cold)
                        row = lookup.get(key, {})
                        c_row = lookup.get((place, 'c', cold), {})
                        speedup = c_row['avg_us'] / row['avg_us'] if row and c_row else ''
                        failure = data['place_errors'].get(place, '')
                        if not row and not failure:
                            failure = 'No timing returned; inspect terminal log'
                        timing = dict(model=model, run=run, place=place, kernel=kernel, cold=cold,
                                      min_us=row.get('min_us', ''), avg_us=row.get('avg_us', ''),
                                      max_us=row.get('max_us', ''), speedup=speedup, status=failure or 'Measured')
                        timings.append(timing)
                        if kernel == 'c':
                            placements.append(timing)
        for row in (row for row in timings if row['model'] == model and row['run'] == 'primary' and not row['cold']):
            key = row['place'], row['kernel']
            cold = next(r for r in timings if (r['place'], r['kernel']) == key and r['cold']
                        and r['model'] == model and r['run'] == 'primary')
            bits = primary['info']['weight_bits']
            packed_size = sum((n * bits + 7) // 8 for n in (600 * 64, 64 * 32, 32 * 6)) + 4 * (64 + 32 + 6)
            verdict.append(dict(model=model, bits=bits, placement=key[0], kernel=key[1],
                accuracy=primary['accuracy'][key[1]], stored_bytes=primary['info']['model_bytes'],
                theoretical_weight_packed_bytes_plus_bias=packed_size, warm_us=row['avg_us'],
                cold_us=cold['avg_us'], cold_status=cold['status'],
                speedup_vs_c=row['speedup'], status=row['status']))
    for name, rows in [
        ('task6_agreement.csv', agreements), ('task7_memory.csv', placements),
        ('task8_kernels.csv', timings), ('task9_verdict.csv', verdict),
    ]:
        write_table(name, rows)


if __name__ == '__main__':
    main()
