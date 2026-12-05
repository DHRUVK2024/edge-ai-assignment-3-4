"""Verify Team 08 model exports and compare a fresh execution to the saved NPZs."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = {'float': 32, 'ptq8': 8, 'ptq2': 2, 'qat2': 2}
SHAPES = ((64, 600), (32, 64), (6, 32))


def check_model(path, name, bits):
    with np.load(path, allow_pickle=False) as data:
        assert str(data['name']) == name
        assert str(data['kind']) == ('float' if bits == 32 else 'int8')
        for key in ('mu', 'sd'):
            assert data[key].shape == (6,) and data[key].dtype == np.float32
            assert np.isfinite(data[key]).all()
        assert (data['sd'] > 0).all()
        for i, shape in enumerate(SHAPES):
            integer = bits < 32
            w, b = data[f'Wq{i}' if integer else f'W{i}'], data[f'bq{i}' if integer else f'b{i}']
            assert w.shape == shape and b.shape == (shape[0],)
            assert w.dtype == (np.int8 if integer else np.float32)
            assert b.dtype == (np.int32 if integer else np.float32)
            assert np.isfinite(w).all() and np.isfinite(b).all()
            if integer:
                assert int(data['bits']) == bits
                assert np.abs(w.astype(np.int32)).max() <= 2 ** (bits - 1) - 1
                for key in (f'in_scale{i}', f'w_scale{i}'):
                    assert np.isfinite(data[key]) and data[key] > 0
                worst_acc = np.abs(w.astype(np.int64)).sum(axis=1) * 127 + np.abs(b.astype(np.int64))
                assert (worst_acc <= np.iinfo(np.int32).max).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--compare', type=Path, help='directory from independent notebook execution')
    cli = parser.parse_args()
    base = cli.directory or ROOT
    with tempfile.TemporaryDirectory() as scratch:
        for name, bits in MODELS.items():
            path = base / f'model_{name}.npz'
            check_model(path, name, bits)
            subprocess.run([sys.executable, str(ROOT / 'export_model.py'), str(path),
                            '--out', str(Path(scratch) / f'{name}.h')], check=True)
            if cli.compare:
                with np.load(path, allow_pickle=False) as saved, np.load(cli.compare / path.name, allow_pickle=False) as new:
                    assert set(saved.files) == set(new.files)
                    for key in saved.files:
                        np.testing.assert_array_equal(saved[key], new[key], err_msg=f'{name}/{key}')
                assert path.read_bytes() == (cli.compare / path.name).read_bytes()
                print(f'{name}: independent execution reproduced every array and the NPZ bytes', flush=True)
            print(f'{path.name} SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}', flush=True)


if __name__ == '__main__':
    main()
