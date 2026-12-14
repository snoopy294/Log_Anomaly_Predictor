"""Reproducible review experiments; prototypes do not modify production code.

Run from the repository root: python scripts/performance_review.py
Times include prototype setup unless a case explicitly says kernel-only.
These are workload-specific measurements, not universal speed guarantees.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets import BENIGN_LABELS
from benchmark import _peer_window_stats
from benchmark_metrics import per_attack_metrics, is_benign
from detector_bundle import DetectorRuntime, load_detector_bundle


# make_sequences_from_events and suppression_masks were replaced by their
# vectorized versions after this review; baselines come from the reviewed commit.
BASELINE_REF = 'c4c0ea14'


def extracted(name, path='new.py'):
    """Execute a pure function's AST, as of BASELINE_REF, without importing training/TF."""
    import subprocess
    source = subprocess.run(['git', 'show', f'{BASELINE_REF}:{path}'], cwd=ROOT, capture_output=True,
                            check=True).stdout.decode('utf-8')
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = {'np': np, 'pd': pd}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'new.py', 'exec'), env)
    return env[name]


# Label semantics changed after the review (numeric label now decides binary
# truth); the speedup case benchmarks the reviewed scalar against its vector form.
normalize_label = extracted('normalize_label', 'datasets.py')


def timed(fn, repeats):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - start)
    return result, samples


def compare(report, name, old, new, check, repeats=3, **context):
    a, _ = timed(old, 1)
    b, _ = timed(new, 1)
    check(a, b)
    # Alternate execution order to reduce order/thermal bias.
    ta, tb = [], []
    for i in range(repeats):
        for fn, target in ((old, ta), (new, tb)) if i % 2 == 0 else ((new, tb), (old, ta)):
            _, elapsed = timed(fn, 1)
            target.extend(elapsed)
    entry = dict(baseline_seconds=ta, prototype_seconds=tb,
                 speedup=statistics.median(ta) / statistics.median(tb),
                 parity='passed', **context)
    report['cases'][name] = entry
    print(name, json.dumps(entry), flush=True)


def labels_vector(attack, numeric):
    # Preserve scalar int(numeric)==0 behavior for fractional finite numbers.
    number = pd.to_numeric(pd.Series(numeric), errors='coerce').to_numpy(float)
    text = pd.Series(['' if a is None else str(a).strip() for a in attack])
    benign = text.str.lower().isin(BENIGN_LABELS).to_numpy()
    benign = benign | (np.isfinite(number) & (np.trunc(number) == 0))
    return np.where(benign, 'BENIGN', text.to_numpy()).tolist()


def sequences_vector(df, tok_map, seq_len, step):
    ordered = df.sort_values(['entity_id', 'timestamp']).copy()
    ordered['tok_id'] = ordered['token_str'].map(tok_map).fillna(1).astype(np.int32)
    parts = [[] for _ in range(6)]
    for ent, g in ordered.groupby('entity_id', sort=False):
        if len(g) <= seq_len:
            continue
        tok = g['tok_id'].to_numpy(np.int32)
        target = slice(seq_len, None, step)
        values = [np.lib.stride_tricks.sliding_window_view(tok[:-1], seq_len)[::step],
                  tok[target], g['timestamp'].astype('int64').to_numpy()[target],
                  np.full(len(tok[target]), ent, dtype=object),
                  g['Label'].astype(str).to_numpy(object)[target],
                  g['event_row_id'].to_numpy(np.int64)[target]]
        for p, v in zip(parts, values):
            p.append(v)
    return tuple(np.concatenate(p) for p in parts)


def recall_only(labels, scores, threshold):
    labels = pd.Series(labels).fillna('').astype(str)
    codes, unique = pd.factorize(labels, sort=True)
    total = np.bincount(codes, minlength=len(unique))
    hit = np.bincount(codes, weights=np.asarray(scores) >= threshold, minlength=len(unique))
    return {str(k): float(hit[i] / total[i]) for i, k in enumerate(unique) if not is_benign([k])[0]}


def sequences_contiguous(df, tok_map, seq_len, step):
    ordered = df.sort_values(['entity_id', 'timestamp'])
    tok = ordered['token_str'].map(tok_map).fillna(1).to_numpy(np.int32)
    ent = ordered['entity_id'].to_numpy(object)
    pos = np.arange(len(ent))
    starts = np.maximum.accumulate(np.where(np.r_[True, ent[1:] != ent[:-1]], pos, 0))
    offsets = pos - starts - seq_len
    ends = pos[(offsets >= 0) & (offsets % step == 0)]
    windows = np.lib.stride_tricks.sliding_window_view(tok, seq_len)
    return (windows[ends-seq_len], tok[ends], ordered['timestamp'].astype('int64').to_numpy()[ends],
            ent[ends], ordered['Label'].astype(str).to_numpy(object)[ends],
            ordered['event_row_id'].to_numpy(np.int64)[ends])


def peer_incremental(codes, width):
    current, history = {}, {}
    overlap = 0
    n = len(codes)
    fanout, novelty = np.empty(n, np.int64), np.empty(n)
    def change(table, other, key, delta):
        before = key in table and key in other
        count = table.get(key, 0) + delta
        if count:
            table[key] = count
        else:
            del table[key]
        return int(key in table and key in other) - int(before)
    for i, value in enumerate(codes):
        key = int(value)
        if i >= 2 * width:
            overlap += change(history, current, int(codes[i - 2 * width]), -1)
        if i >= width:
            moved = int(codes[i - width])
            overlap += change(current, history, moved, -1)
            overlap += change(history, current, moved, 1)
        overlap += change(current, history, key, 1)
        fanout[i] = len(current)
        novelty[i] = (len(current) - overlap) / len(current)
    return fanout, novelty


def feature_vector(frame, runtime):
    ordered = frame.sort_values(['entity_id', 'timestamp'], kind='stable')
    # Tokenize each event once, including this cost in the timed prototype.
    tokens = np.asarray([runtime.token_id(e) for e in ordered.to_dict('records')])
    peers = pd.factorize(ordered['dst_id'].astype(str))[0]
    byte = np.log1p(np.clip(ordered['bytes'].to_numpy(float), 0, None))
    entities = ordered['entity_id'].to_numpy()
    starts = np.flatnonzero(np.r_[True, entities[1:] != entities[:-1]])
    ends = np.r_[starts[1:], len(ordered)]
    out = []
    w = runtime.seq_len + 1
    for s, e in zip(starts, ends):
        if e - s < w:
            continue
        tw = np.lib.stride_tricks.sliding_window_view(tokens[s:e], w)
        dw = np.lib.stride_tricks.sliding_window_view(peers[s:e], w)
        bw = np.lib.stride_tricks.sliding_window_view(byte[s:e], w)
        def counts(windows):
            counts = (windows[:, :, None] == windows[:, None, :]).sum(axis=2)
            return np.rint((1 / counts).sum(axis=1)), counts.max(axis=1) / w
        tu, tt = counts(tw)
        du, dt = counts(dw)
        out.append(np.column_stack([tu, tt, du, dt, bw.mean(axis=1), bw.std(axis=1),
                                    tw[:, -1] == tw[:, -2], np.ones(len(tw))]))
    return np.concatenate(out)


def feature_contiguous(frame, runtime):
    ordered = frame.sort_values(['entity_id', 'timestamp'], kind='stable')
    byte = np.log1p(np.clip(ordered['bytes'].to_numpy(float), 0, None))
    bins = np.clip(np.searchsorted(runtime.edges, byte, side='right') - 1, 0, len(runtime.edges)-2)
    dst = ordered['dst_id'].astype(str)
    dst_token = ('DST=' + dst).where(dst.isin(runtime.destinations), 'DST=OTHER')
    byte_token = np.asarray([f'BYTES_Q{i}' for i in range(len(runtime.edges)-1)])[bins]
    token = ordered['event_type'].astype(str) + '|' + dst_token + '|' + byte_token
    tokens = token.map(runtime.token_map).fillna(1).to_numpy(np.int32)
    peers = pd.factorize(dst)[0]
    entities = ordered['entity_id'].to_numpy()
    pos = np.arange(len(entities))
    starts = np.maximum.accumulate(np.where(np.r_[True, entities[1:] != entities[:-1]], pos, 0))
    ends = pos[pos-starts >= runtime.seq_len]
    w = runtime.seq_len + 1
    def windows(a):
        return np.lib.stride_tricks.sliding_window_view(a, w)[ends-runtime.seq_len]
    tw, dw, bw = windows(tokens), windows(peers), windows(byte)
    def counts(a):
        c = (a[:, :, None] == a[:, None, :]).sum(axis=2)
        return np.rint((1 / c).sum(axis=1)), c.max(axis=1) / w
    tu, tt = counts(tw)
    du, dt = counts(dw)
    return np.column_stack([tu, tt, du, dt, bw.mean(axis=1), bw.std(axis=1),
                            tw[:, -1] == tw[:, -2], np.ones(len(tw))])


def array_parity(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)


def cpu_cases(report):
    raw = pd.read_csv(ROOT / 'data/unsw_nb15_full.csv', nrows=20000, low_memory=False)
    attack = raw['attack_cat'].tolist()
    numeric = raw.get('label', pd.Series(np.nan, index=raw.index)).tolist()
    # Include malformed/missing and fractional values in the parity oracle.
    extra_a = [None, '', ' Normal ', 'Backdoors', 'Foo', np.nan, 'DoS']
    extra_n = [1, None, 'bad', 1, .5, np.nan, 0]
    assert labels_vector(extra_a, extra_n) == [normalize_label(a, n) for a, n in zip(extra_a, extra_n)]
    compare(report, 'unsw_label_normalization',
            lambda: [normalize_label(a, n) for a, n in zip(attack, numeric)],
            lambda: labels_vector(attack, numeric), lambda a, b: np.testing.assert_array_equal(a, b),
            rows=len(raw), source='first 20000 UNSW rows')

    events = pd.read_csv(ROOT / 'data/cicids_clean.csv', nrows=200000)
    events['timestamp'] = pd.to_datetime(events['timestamp'], utc=True)
    events['event_row_id'] = np.arange(len(events))
    events['token_str'] = events['event_type']
    tok_map = {s: i + 2 for i, s in enumerate(events['token_str'].unique())}
    make_seq = extracted('make_sequences_from_events')
    compare(report, 'sequence_construction', lambda: make_seq(events, tok_map, 16, 1),
            lambda: sequences_vector(events, tok_map, 16, 1),
            lambda a, b: [np.testing.assert_array_equal(x, y) for x, y in zip(a, b)], rows=len(events))
    for step in (1, 3):
        compare(report, f'sequence_contiguous_step_{step}', lambda: make_seq(events, tok_map, 16, step),
                lambda: sequences_contiguous(events, tok_map, 16, step),
                lambda a, b: [np.testing.assert_array_equal(x, y) for x, y in zip(a, b)], rows=len(events))

    ordered = events.sort_values(['entity_id', 'timestamp']).copy()
    queries = [(str(r.entity_id), 0) for r in ordered.iloc[::1000].itertuples()]
    def scans():
        return [ordered[ordered['entity_id'].astype(str) == ent].sort_values('timestamp').iloc[pos:pos+17]
                for ent, pos in queries]
    def indexed():
        # Includes building the index, and preserves the original second sort's tie ordering.
        indices = ordered.groupby('entity_id', sort=False).indices
        groups = {ent: ordered.iloc[indices[ent]].sort_values('timestamp') for ent in {q[0] for q in queries}}
        return [groups[ent].iloc[pos:pos+17] for ent, pos in queries]
    compare(report, 'alert_packet_selection', scans, indexed,
            lambda a, b: [pd.testing.assert_frame_equal(x, y) for x, y in zip(a, b)],
            rows=len(ordered), alerts=len(queries), scope='selection only; CSV writes excluded')

    # Fixed synthetic family mixture: first CICIDS rows contain benign traffic only.
    rng = np.random.default_rng(42)
    labels = pd.Series(rng.choice(['BENIGN'] + [f'family{i}' for i in range(12)], 100000,
                                  p=[.7] + [.3/12]*12))
    scores = rng.normal(size=len(labels))
    compare(report, 'recall_without_discarded_auc',
            lambda: {k: v['recall'] for k, v in per_attack_metrics(labels, scores, .5).items()},
            lambda: recall_only(labels, scores, .5),
            lambda a, b: array_parity(list(a.values()), list(b.values())),
            rows=len(labels), families=12, scope='recall consumers only; full AUC report unchanged')

    for cardinality in (4, 10000):
        codes = rng.integers(0, cardinality, 100000)
        compare(report, f'peer_novelty_cardinality_{cardinality}',
                lambda: _peer_window_stats(codes, 128), lambda: peer_incremental(codes, 128),
                lambda a, b: [array_parity(x, y) for x, y in zip(a, b)],
                rows=len(codes), width=128)

    bundle = json.loads((ROOT / 'models/detector_bundle/bundle.json').read_text())
    runtime = DetectorRuntime(bundle, None)
    small = events.iloc[:5000]
    def baseline_features():
        output = []
        for _, g in small.sort_values(['entity_id', 'timestamp'], kind='stable').groupby('entity_id', sort=False):
            records = g.to_dict('records')
            for i in range(runtime.seq_len, len(records)):
                output.append(list(runtime._window_features(records[i-runtime.seq_len:i], records[i], 1.).values()))
        return np.asarray(output)
    compare(report, 'offline_window_features', baseline_features,
            lambda: feature_vector(small, runtime), array_parity, rows=len(small),
            scope='feature stage only, tokenization included; inference and state replay excluded')
    compare(report, 'offline_window_features_contiguous', baseline_features,
            lambda: feature_contiguous(small, runtime), array_parity, rows=len(small),
            scope='feature stage only, vector tokenization included; requires chunking at dataset scale')


def model_cases(report):
    import tensorflow as tf
    import keras
    threads = report['environment'].get('tensorflow_threads', 0)
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(threads)
    bundle, model = load_detector_bundle(ROOT / 'models/detector_bundle')
    report['environment'].update(tensorflow=tf.__version__, keras=keras.__version__,
                                 devices=[str(x) for x in tf.config.list_physical_devices()],
                                 bundle_hashes=bundle['hashes'])
    events = pd.read_csv(ROOT / 'data/cicids_clean.csv', nrows=20000)
    runtime = DetectorRuntime(bundle, model)
    group = max((g for _, g in events.groupby('entity_id')), key=len)
    tokens = np.asarray([runtime.token_id(e) for e in group.to_dict('records')], np.int32)
    w = runtime.seq_len
    x = np.lib.stride_tricks.sliding_window_view(tokens[:-1], w)[:512].copy()
    y = tokens[w:w+len(x)]
    @tf.function(input_signature=[tf.TensorSpec([None, w], tf.int32)])
    def graph(xb):
        return model(xb, training=False)
    @tf.function(input_signature=[tf.TensorSpec([None, w], tf.int32), tf.TensorSpec([None], tf.int32)])
    def picked(xb, yb):
        return tf.gather(model(xb, training=False), yb, batch_dims=1)
    parity = lambda a, b: np.testing.assert_allclose(a, b, rtol=2e-4, atol=1e-7)
    compare(report, 'real_model_batch1_graph', lambda: np.asarray(model(x[:1], training=False)),
            lambda: graph(x[:1]).numpy(), parity, repeats=20, windows=1)
    compare(report, 'real_model_batch512_graph_gather',
            lambda: np.asarray(model(x, training=False))[np.arange(len(x)), y],
            lambda: picked(x, y).numpy(), parity, repeats=5, windows=len(x))
    def dedup_predict():
        unique, inverse = np.unique(x, axis=0, return_inverse=True)
        return graph(unique).numpy()[inverse, y]
    compare(report, 'real_model_batch512_deduplicate',
            lambda: np.asarray(model(x, training=False))[np.arange(len(x)), y],
            dedup_predict, parity, repeats=5, windows=len(x),
            unique_contexts=len(np.unique(x, axis=0)),
            scope='exact repeated contexts within batch, includes dedup/reconstruction; hit-rate dependent')
    compare(report, 'real_model_serial_to_batch',
            lambda: np.concatenate([np.asarray(model(row[None], training=False)) for row in x[:64]]),
            lambda: graph(x[:64]).numpy(), parity, repeats=3, windows=64,
            scope='offline throughput, not batch-one response latency; offline runtime already batches')
    # Measure the actual end-to-end offline scorer, changing only the inference callable.
    from detector_bundle import score_events_batched
    sample = events.iloc[:1500].copy()
    sample['timestamp'] = pd.to_datetime(sample['timestamp'], utc=True)
    def score(use_graph):
        rt = DetectorRuntime(bundle, (lambda xb, training=False: graph(xb)) if use_graph else model)
        return score_events_batched(sample, rt)
    compare(report, 'offline_runtime_graph_only', lambda: score(False), lambda: score(True),
            lambda a, b: pd.testing.assert_frame_equal(a, b, rtol=2e-4, atol=1e-6),
            rows=len(sample), scope='actual score_events_batched including preprocessing and state replay')
    nll_oracle = DetectorRuntime(bundle, model).compute_nll_batch(sample)
    def replay_only():
        rt = DetectorRuntime(bundle, model)
        rt.compute_nll_batch = lambda events, batch_size=512: nll_oracle
        return score_events_batched(sample, rt)
    compare(report, 'offline_runtime_free_nll_oracle', lambda: score(False), replay_only,
            lambda a, b: pd.testing.assert_frame_equal(a, b), rows=len(sample),
            scope='idealized removal of ALL batch NLL preprocessing/inference; replay unchanged, not deployable')


def extra_cases(report):
    suppression_masks = extracted('suppression_masks', 'benchmark_metrics.py')
    rng = np.random.default_rng(42)
    n = 50000
    frame = pd.DataFrame({'entity_id': rng.choice(['a', 'b', 'c', 'd'], n),
                          'timestamp': pd.date_range('2020-01-01', periods=n, freq='s', tz='UTC'),
                          'score': np.ones(n)})
    def arrays():
        raw = frame['score'].to_numpy(float) >= .5
        kept = raw.copy()
        entity = frame['entity_id'].astype(str).to_numpy()
        timestamp = pd.to_datetime(frame['timestamp'], utc=True).dt.as_unit('ns').astype('int64').to_numpy()
        last = {}
        for i in np.flatnonzero(kept):
            key, now = entity[i], timestamp[i]
            if key in last and now-last[key] < 300_000_000_000:
                kept[i] = False
            else:
                last[key] = now
        return raw, kept
    compare(report, 'suppression_array_access', lambda: suppression_masks(frame, 'score', .5), arrays,
            lambda a, b: [np.testing.assert_array_equal(x, y) for x, y in zip(a, b)],
            rows=n, scope='50k threshold crossings; 4 entities, 300s cooldown, no allowlist')
    import math
    path = ROOT / 'experiments/malware_tabnet_keras.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'shannon_entropy')
    env = {'math': math}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), env)
    payload = rng.integers(0, 256, 1024*1024, dtype=np.uint8).tobytes()
    def entropy():
        freq = np.bincount(np.frombuffer(payload, dtype=np.uint8), minlength=256)
        prob = freq[freq > 0] / len(payload)
        return float(-(prob * np.log2(prob)).sum())
    compare(report, 'experimental_byte_entropy', lambda: env['shannon_entropy'](payload), entropy,
            array_parity, bytes=len(payload), scope='synthetic bytes; no PE parsing or file I/O')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=['cpu', 'model', 'extra', 'all'], default='all')
    parser.add_argument('--out', default='performance-review-results.json')
    parser.add_argument('--threads', type=int, default=0, help='TF inter/intra threads; 0 uses defaults')
    args = parser.parse_args()
    report = {'environment': {'python': sys.version, 'platform': platform.platform(),
                              'processor': platform.processor(), 'numpy': np.__version__,
                              'pandas': pd.__version__, 'tensorflow_threads': args.threads}, 'cases': {}}
    report['source_sha256'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                               for p in ['datasets.py', 'new.py', 'benchmark.py',
                                         'benchmark_metrics.py', 'detector_bundle.py']}
    try:
        if args.suite in ('cpu', 'all'):
            cpu_cases(report)
        if args.suite in ('model', 'all'):
            model_cases(report)
        if args.suite in ('extra', 'all'):
            extra_cases(report)
    finally:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
