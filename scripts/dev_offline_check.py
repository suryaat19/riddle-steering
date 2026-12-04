#!/usr/bin/env python
"""Developer check: run all five stages for real, with no GPU and no API key.

Builds a tiny randomly-initialised Qwen2 model and a byte-level BPE tokenizer on
disk, then runs every stage script against it. Annotation caches are pre-seeded so
the OpenRouter client finds nothing to do and never calls out.

This verifies the wiring — argument plumbing, file handoffs between stages, the
output schema — in under a minute on a laptop. The numbers it produces are
meaningless: the weights are random, so expect gates G3 and G4 to fail.

    python scripts/dev_offline_check.py

Artefacts land in runs_e2e/ and .tiny_model/, both git-ignored. Delete them when
you are done.
"""
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'src'))

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

MODEL_DIR = ROOT / '.tiny_model'
RUN = ROOT / 'runs_e2e' / 'telugu_default'

# ---------------------------------------------------------------- tiny model
# A real byte-level BPE (vocab.json + merges.txt) so AutoTokenizer builds a genuine
# Qwen2Tokenizer, exercising the same code path as the real model directory.
if not MODEL_DIR.exists():
    from tokenizers import pre_tokenizers
    MODEL_DIR.mkdir(parents=True)

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    specials = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    for sp in specials:
        vocab[sp] = len(vocab)
    (MODEL_DIR / 'vocab.json').write_text(json.dumps(vocab, ensure_ascii=False),
                                          encoding='utf-8')
    (MODEL_DIR / 'merges.txt').write_text('#version: 0.2\n', encoding='utf-8')

    tok_conf = {
        'tokenizer_class': 'Qwen2Tokenizer',
        'model_max_length': 2048,
        'bos_token': None,
        'eos_token': '<|im_end|>',
        'pad_token': '<|endoftext|>',
        'unk_token': None,
        'clean_up_tokenization_spaces': False,
        'added_tokens_decoder': {
            str(vocab[sp]): {'content': sp, 'special': True, 'single_word': False,
                             'lstrip': False, 'rstrip': False, 'normalized': False}
            for sp in specials
        },
        'chat_template': ("{% for m in messages %}{{ m['content'] }}{% endfor %}"
                          "{% if add_generation_prompt %}{{ ' ' }}{% endif %}"),
    }
    (MODEL_DIR / 'tokenizer_config.json').write_text(json.dumps(tok_conf, indent=1),
                                                     encoding='utf-8')

    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=4096, tie_word_embeddings=True,
                      eos_token_id=vocab['<|im_end|>'], bos_token_id=None)
    torch.manual_seed(0)
    Qwen2ForCausalLM(cfg).save_pretrained(MODEL_DIR)

    from transformers import AutoTokenizer as _AT
    _t = _AT.from_pretrained(MODEL_DIR)
    print('built tiny model at', MODEL_DIR, '| tokenizer', type(_t).__name__,
          '| ascii tokens', len(_t('hello world')['input_ids']),
          '| telugu tokens', len(_t('\u0c2e\u0c4a\u0c17\u0c4d\u0c17')['input_ids']))

BASE = ['--config', 'configs/default.yaml',
        '--set', f'model_id={MODEL_DIR}',
        '--set', 'out_dir=runs_e2e',
        '--set', 'language=telugu',
        '--set', 'dtype=float32',
        '--set', 'attn_implementation=eager',
        '--set', 'device_map=cpu',
        '--set', 'n_riddles=16',
        '--set', 'n_heldout=6',
        '--set', 'max_model_len=512',
        '--set', 'max_new_tokens=24',
        '--set', 'gen_batch_size=4',
        '--set', 'min_chains_for_vector=3',
        '--set', 'patch_n=3',
        '--set', 'patch_window=96',
        '--set', 'alphas=[-1.0, 0.0, 1.0]',
        '--set', 'n_steer=4',
        '--set', 'max_new_tokens_steer=16',
        '--set', 'steer_batch_size=2',
        '--set', 'n_repeat_annotations=2',
        '--set', 'annot_backend=openrouter',   # caches are pre-seeded; never load a real annotator
        '--set', 'n_spotcheck=3']

env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), OPENROUTER_API_KEY='dummy-not-used')


def run(stage, extra=()):
    print('\n' + '=' * 70)
    print('STAGE', stage)
    print('=' * 70)
    r = subprocess.run([sys.executable, f'scripts/{stage}'] + BASE + list(extra),
                       env=env, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip().split('\n')
    for line in out[-22:]:
        print(' ', line)
    if r.returncode != 0:
        print('FAILED with exit', r.returncode)
        sys.exit(1)
    return r


def fake_annotation(chain, rng):
    """Produce plausible annotator output covering most of the chain."""
    words = chain.split()
    if len(words) < 6:
        words = (words + ['w1'] * 6)[:6]
    cut = max(2, len(words) // 3)
    parts = [('deduction', ' '.join(words[:cut])),
             ('backtracking', ' '.join(words[cut:cut * 2])),
             ('uncertainty-estimation', ' '.join(words[cut * 2:]))]
    rng.shuffle(parts)
    return ''.join(f'["{lab}"]{txt}["end-section"]' for lab, txt in parts if txt.strip())


run('01_generate.py')

# seed the stage-2 cache so no API call happens
rng = random.Random(0)
parsed = [json.loads(line) for line in open(RUN / 'parsed_telugu_default.jsonl', encoding='utf-8')]
usable = [r for r in parsed if r['closed'] and len(r['chain']) > 50]
print(f'\n[seed] {len(usable)} usable chains of {len(parsed)}; seeding annotation cache')
if not usable:
    print('[seed] tiny model produced no closed chains; forcing chains so stages 3-5 run')
    for r in parsed:
        r['chain'] = ' '.join(f'w{i % 200}' for i in range(40))
        r['closed'] = True
        r['has_answer'] = True
        r['pred'] = 'w7'
        r['chain_chars'] = len(r['chain'])
    with open(RUN / 'parsed_telugu_default.jsonl', 'w', encoding='utf-8') as fh:
        for r in parsed:
            fh.write(json.dumps(r, ensure_ascii=False) + '\n')
    usable = parsed

with open(RUN / 'annot_telugu_default.jsonl', 'w', encoding='utf-8') as fh:
    for r in usable:
        fh.write(json.dumps({'id': r['cid'], 'annotated': fake_annotation(r['chain'], rng)},
                            ensure_ascii=False) + '\n')
with open(RUN / 'annot_repeat_telugu_default.jsonl', 'w', encoding='utf-8') as fh:
    for r in usable[:2]:
        fh.write(json.dumps({'id': r['cid'] + '#r2',
                             'annotated': fake_annotation(r['chain'], rng)},
                            ensure_ascii=False) + '\n')

run('02_annotate.py')
run('03_extract.py')
run('04_steer.py')

# seed the stage-5 cache
steered = [json.loads(line) for line in open(RUN / 'steered.jsonl', encoding='utf-8')]
gens = [r for r in steered if r.get('kind') == 'gen']
print(f'\n[seed] {len(gens)} steered generations; seeding steered annotation cache')
with open(RUN / 'annot_steered.jsonl', 'w', encoding='utf-8') as fh:
    for r in gens:
        chain = r['raw'].split('</think>')[0] or ' '.join(f'w{i}' for i in range(30))
        if len(chain) <= 50:
            chain = ' '.join(f'w{i % 150}' for i in range(40))
        key = f"{r['cid']}|{r['target']}|{r['alpha']}"
        fh.write(json.dumps({'id': key, 'annotated': fake_annotation(chain, rng)},
                            ensure_ascii=False) + '\n')
# stage 5 re-parses raw text, so make sure chains are long enough to be annotated
with open(RUN / 'steered.jsonl', 'w', encoding='utf-8') as fh:
    for r in steered:
        if r.get('kind') == 'gen':
            body = ' '.join(f'w{i % 150}' for i in range(40))
            r['raw'] = f'{body}</think>\nANSWER: w7'
        fh.write(json.dumps(r, ensure_ascii=False) + '\n')

run('05_analyze.py')

print('\n' + '=' * 70)
print('OUTPUT FILES')
print('=' * 70)
for p in sorted(RUN.rglob('*')):
    if p.is_file():
        print(f'  {p.stat().st_size / 1024:8.1f} KB  {p.relative_to(RUN)}')

print('\n--- summary.csv')
print(Path(RUN / 'summary.csv').read_text())
first = sorted((RUN / 'targets').iterdir())[0]
print(f'--- targets/{first.name}/gates.csv')
print((first / 'gates.csv').read_text())
print(f'--- targets/{first.name}/dose_response.csv')
print((first / 'dose_response.csv').read_text())
print('--- result.json decision')
res = json.load(open(RUN / 'result.json'))
for name, r in res['per_target'].items():
    print(f"  {name}: layer {r['layer']} of {res['n_layers']}, "
          f"split-half {r['split_half_cosine']}, all gates {r['all_gates_passed']}")
print('  skipped:', res['skipped'])
print('  decision:', res['decision'])
