"""Build manifests from the release used by the zero-shot identity paper."""
import argparse
import csv
import pickle
from pathlib import Path

import numpy as np

from .data import COUNTS, annotation, prepare_parts
from experiments.par_resolution.core import sha

RELEASE = 'https://github.com/valencebond/Rethinking_of_PAR/tree/5f09ea67778ff8a3d83b2bb9a4a9b998df0c4333/data'
SPECS = {
    'rapv1': COUNTS['rapv1'],
    'rapv2': (50957, 16986, 16985, 54),
    'peta_zs': (11241, 3826, 3933, 35),
    'rap_zs': (17062, 4648, 4928, 53),
}
SPLIT_HASHES = {
    'peta_zs': '2ea38972e1bd4c5fae30f0e1d4d604cc572dcbef02dd16cf773ed7cf835ad54e',
    'rap_zs': '75dbce4c9990bd12b67787ccd7af2fa6bea71d5a7ad295ec1421007b8de7cbc8',
    'rapv2': '60691986dd2a96e7c0762d8d1d40eaa0ac83bfe7ce9fb5867ff129b1828cbe32',
}
IDENTITY_COUNTS = {'peta_zs': (5233, 1760, 1706), 'rap_zs': (1566, 505, 518)}
RAPV1_ORDER = [*range(9, 43), 1, 2, 3, 0, 4, 5, 6, 7, 8, *range(43, 51)]


class DatasetRecord(dict):
    """Dictionary stand-in for the release's EasyDict."""


class ReleaseUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('easydict', 'EasyDict'):
            return DatasetRecord
        if (module, name) in {
            ('numpy.core.multiarray', '_reconstruct'), ('numpy.core.multiarray', 'scalar'),
            ('numpy', 'ndarray'), ('numpy', 'dtype'), ('builtins', 'range'),
        }:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'Unsupported split object: {module}.{name}')


def release_parts(dataset, path):
    if sha(path) != SPLIT_HASHES[dataset]:
        raise ValueError('Split SHA-256 does not match the pinned author release')
    with path.open('rb') as stream:
        record = ReleaseUnpickler(stream).load()
    names = np.asarray(record['image_name'], dtype=str)
    labels = np.asarray(record['label'])
    columns = np.asarray(record['label_idx']['eval'])
    all_attrs = list(map(str, record['attr_name']))
    if (labels.shape != (len(names), len(all_attrs))
            or columns.shape != (SPECS[dataset][-1],)
            or columns.dtype.kind not in 'iu' or np.any(columns < 0)
            or np.any(columns >= len(all_attrs)) or len(set(columns)) != len(columns)):
        raise ValueError('Invalid label schema or selected columns')
    attrs = [all_attrs[i] for i in columns]
    parts = {}
    for split in ('train', 'val', 'test'):
        indices = np.asarray(record['partition'][split])
        if dataset == 'rapv2':
            indices = indices[0]
        if indices.ndim != 1 or indices.dtype.kind not in 'iu' or np.any(indices < 0) or np.any(indices >= len(names)):
            raise ValueError(f'Invalid published indices for {split}')
        parts[split] = (names[indices].tolist(), labels[np.ix_(indices, columns)])
    return attrs, parts, record


def peta_identities(record, mat):
    from scipy.io import loadmat
    peta = loadmat(mat, simplify_cells=True)['peta']
    data = peta['data']
    names = [f'{i:05d}.png' for i in data[:, 0]]
    if (names != list(record['image_name'])
            or list(map(str, peta['attribute'])) != list(map(str, record['attr_name']))
            or not np.array_equal(data[:, 4:], record['label'])):
        raise ValueError('PETA MAT does not match the published split images, names and labels')
    return dict(zip(names, map(str, data[:, 1]), strict=True))


def csv_identities(path):
    with path.open(newline='') as stream:
        rows = [(row['id'], row['identity']) for row in csv.DictReader(stream)]
    identities = dict(rows)
    if len(identities) != len(rows) or not all(identities.values()):
        raise ValueError('Duplicate image or missing identity in source mapping')
    return identities


def rap_identities(path):
    if path.suffix.lower() == '.csv':
        return csv_identities(path)
    from scipy.io import loadmat
    source = loadmat(path, simplify_cells=True)['RAP_annotation']
    names = np.asarray(source['name']).ravel()
    ids = np.asarray(source['person_identity']).ravel()
    if len(ids) > len(names) or len(set(map(str, names))) != len(names):
        raise ValueError('Invalid RAPv2 person identity annotation')
    return {str(name): str(int(person)) for name, person in zip(names[:len(ids)], ids)
            if np.isfinite(person) and person > 0}


def prepare(dataset, annotation_file, images, output, identity_file=None, published_split_only=False):
    if published_split_only and (dataset != 'rap_zs' or identity_file is not None):
        raise ValueError('Published-split-only is a RAP-ZS smoke fallback without an identity file')
    identities = None
    provenance = {'release': 'partition_0' if dataset.startswith('rapv') else 'zs_run0'}
    if dataset == 'rapv1':
        attrs, parts = annotation(dataset, annotation_file)
        attrs = [attrs[i] for i in RAPV1_ORDER]
        parts = {split: (names, labels[:, RAPV1_ORDER]) for split, (names, labels) in parts.items()}
        provenance.update(source='https://github.com/valencebond/RAP-dataset', validation_seed=42)
    else:
        attrs, parts, record = release_parts(dataset, annotation_file)
        provenance['source'] = RELEASE
        if dataset in IDENTITY_COUNTS:
            if published_split_only:
                provenance.update(identity_audit='unverified', smoke_only=True)
            elif identity_file is None:
                raise ValueError('Provide PETA.mat or the RAPv2 identity MAT/CSV')
            else:
                identities = (peta_identities(record, identity_file) if dataset == 'peta_zs'
                              else rap_identities(identity_file))
                try:
                    counts = tuple(len({identities[name] for name in ids}) for ids, _ in parts.values())
                except KeyError as exc:
                    raise ValueError(f'Missing identity for release image {exc.args[0]}') from exc
                if counts != IDENTITY_COUNTS[dataset]:
                    raise ValueError(f'Identity counts differ from release: {counts}')
                provenance.update(identity_source=str(identity_file.resolve()),
                                  identity_sha256=sha(identity_file), identity_counts=counts)
    prepare_parts(dataset, annotation_file, images, output, attrs, parts, SPECS[dataset],
                  partition=0 if dataset.startswith('rapv') else 'run0',
                  identities=identities, provenance=provenance)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument('--dataset', choices=SPECS, required=True)
    for flag in ('annotation', 'images', 'output'):
        cli.add_argument('--' + flag, type=Path, required=True)
    cli.add_argument('--identity', type=Path)
    cli.add_argument('--published-split-only', action='store_true')
    args = cli.parse_args()
    prepare(args.dataset, args.annotation, args.images, args.output, args.identity, args.published_split_only)
