
import argparse
import sys
from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import struct
from urllib.request import urlopen

DEFAULT_OUT = Path('target/ora-eval')
DATA_REV = 'e14d1967ab5158458babf2b79c894667b6df20f5'
WEIGHT_REV = '849378c8db0d4537b7c6731738147378729d8920'
INDEX_HASH = '0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947'
REF_HASH = '6ad492ae43420865c5fa0fb73b1fab16a71a2c285f7ed9028a2293cf3dee3957'
CORPUS_HASH = '73ceaac264cee79a0b05b508000210d97bde7c4d83907ce7bb6855e1b9d42b38'
TOKEN_FILES = {
    'tiktoken.model': '0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315',
    'tokenizer_config.json': '905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15',
    'encoding_qwen4.py': '65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7',
}
TYPES = {'I64': 'q', 'I32': 'i', 'F32': 'f', 'U8': 'B'}
SLICES = {'smoke': (4, 48, 768), 'wide': (16, 128, 5120), 'holdout': (None, None, 5120)}

def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()

def checked_file(path, url, expected, fetch):
    if not path.exists() and fetch:
        temporary = path.with_suffix(path.suffix + '.partial')
        with urlopen(url, timeout=90) as response, temporary.open('wb') as file:
            shutil.copyfileobj(response, file)
        if sha(temporary) != expected:
            raise ValueError(f'Checksum mismatch for {url}')
        temporary.replace(path)
    if sha(path) != expected:
        raise ValueError(f'Checksum mismatch for {path}')

def select_cases(suite, conversations, excluded):
    case_limit, row_limit, context = SLICES[suite]
    counts = Counter()
    selected = []
    for index, case, positions in conversations:
        category = case['id'].split('-')[0]
        if case['id'] in excluded or (case_limit is not None and counts[category] >= case_limit):
            continue
        if row_limit is None:
            rows = positions if len(case['ids']) <= context else []
        else:
            rows = [position for position in positions if position + 2 <= context][:row_limit]
            if len(rows) < row_limit:
                continue
        if rows:
            selected.append((index, case, rows))
            counts[category] += 1
    return selected, counts

def read_reference(suite, maps, metadata, corpus):
    conv_off = maps['conv_off']
    row_off = maps['row_off']
    conversations = []
    for index, case in enumerate(corpus):
        begin, end = conv_off[index:index + 2]
        assert maps['tokens'][begin:end].tolist() == case['ids'], case['id']
        assert case['id'] == metadata['ids'][index], case['id']
        assert case['source'] == metadata['sources'][index], case['id']
        assert row_off[end] == row_off[end - 1], case['id']
        positions = []
        for pos in range(begin, end - 1):
            scored = row_off[pos + 1] > row_off[pos]
            assert scored == (maps['roles'][pos + 1] == 1), (case['id'], pos)
            if scored:
                positions.append(pos - begin)
        conversations.append((index, case, positions))
    conversations.sort(key=lambda item: hashlib.sha256(('ion-bf16-v1:' + item[1]['id']).encode()).digest())

    excluded = set()
    for slice_name in SLICES:
        candidates, counts = select_cases(slice_name, conversations, excluded)
        if slice_name == suite:
            break
        excluded.update(case['id'] for _, case, _ in candidates)

    result = []
    teacher_agrees_with_own_trace = 0
    teacher_ties = 0
    for index, case, selected in candidates:
        begin = conv_off[index]
        rows = []
        for position in selected:
            pos = begin + position
            low, high = row_off[pos:pos + 2]
            ids = maps['topk_ids'][low:high].tolist()
            logprobs = maps['topk_lp'][low:high].tolist()
            assert logprobs[0] == max(logprobs), (case['id'], pos)
            if len(logprobs) > 1 and logprobs[0] == logprobs[1]:
                teacher_ties += 1
            if ids[0] == maps['tokens'][pos + 1]:
                teacher_agrees_with_own_trace += 1
            rows.append({'position': position, 'ids': ids, 'logprobs': logprobs,
                         'leftover': maps['leftover'][pos]})
        result.append({'id': case['id'], 'tokens': case['ids'][:rows[-1]['position'] + 2], 'rows': rows})
    summary = {'conversations_by_category': dict(counts), 'input_ids': sum(len(c['tokens']) for c in result),
               'positions': sum(len(c['rows']) for c in result),
               'teacher_argmax_matches_generated_trace': teacher_agrees_with_own_trace,
               'teacher_top_logprob_ties': teacher_ties}
    return result, summary

def main():
    parser = argparse.ArgumentParser(
        description=(
            'Prepare deterministic teacher-forced prefixes from the pinned Basalt BF16 reference.'
        ) if sys.flags.optimize < 2 else None,
    )
    parser.add_argument('suite', choices=SLICES)
    parser.add_argument('--candidate', type=Path, help='Check candidate tokenizer files against the original revision')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--fetch', action='store_true', help='Download missing reference and tokenizer files')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset_url = f'https://huggingface.co/datasets/jesdga/basalt-quality-v2/resolve/{DATA_REV}/qwen4-35b-a3b'
    model_url = f'https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{WEIGHT_REV}'
    ref = args.out / 'basalt-bf16-assistant.safetensors'
    corpus_file = args.out / 'basalt-corpus.jsonl'
    checked_file(ref, f'{dataset_url}/ref_qwen4_35b_assistant.safetensors?download=true', REF_HASH, args.fetch)
    checked_file(corpus_file, f'{dataset_url}/corpus.jsonl', CORPUS_HASH, args.fetch)
    for name, expected in {'model.safetensors.index.json': INDEX_HASH, **TOKEN_FILES}.items():
        checked_file(args.out / f'bf16-{name}', f'{model_url}/{name}', expected, args.fetch)
    if args.candidate:
        for name, expected in TOKEN_FILES.items():
            if sha(args.candidate / name) != expected:
                raise ValueError(f'Candidate tokenizer mismatch: {name}')
    corpus = [json.loads(line) for line in corpus_file.read_text(encoding='utf-8').splitlines()]
    with ref.open('rb') as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header_len = struct.unpack_from('<Q', data)[0]
        start = 8 + header_len
        header = json.loads(data[8:start])
        metadata = header.pop('__metadata__')
        assert metadata['model'] == 'Qwen/Qwen4-35B-A3B (BF16)'
        assert metadata['model_index_sha256'] == INDEX_HASH
        assert json.loads(metadata['settings'])['dtype'] == 'bfloat16'
        for key in ('ids', 'sources'):
            metadata[key] = json.loads(metadata[key])
        views = {name: memoryview(data)[start + spec['data_offsets'][0]:start + spec['data_offsets'][1]].cast(TYPES[spec['dtype']])
                 for name, spec in header.items()}
        try:
            cases, summary = read_reference(args.suite, views, metadata, corpus)
        finally:
            for view in views.values():
                view.release()
    output = args.out / f'basalt-{args.suite}.json'
    with output.open('w', encoding='utf-8') as file:
        json.dump({'slice': args.suite, 'source': f'jesdga/basalt-quality-v2@{DATA_REV} (Qwen/Qwen4-35B-A3B@{WEIGHT_REV})',
                   'summary': summary, 'cases': cases}, file, separators=(',', ':'))
        file.write('\n')
    print(output)
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
