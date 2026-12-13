"""Optional local 4-bit Qwen backend, converted from the pinned original weights."""
import json
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL_PATH = Path(__file__).parent / '.cache/qwen3b_mlx4'


def load_qwen():
    model, tokenizer = load(str(MODEL_PATH), tokenizer_config={'trust_remote_code': False})
    mx.set_cache_limit(512 * 1024**2)
    metadata = json.loads((MODEL_PATH / 'source_revision.json').read_text())
    metadata.update(backend='mlx', dtype='4bit', path=str(MODEL_PATH))
    return model, tokenizer, metadata


def next_logits(model, inputs):
    # Same Qwen forward pass, projecting only the final position to vocabulary.
    hidden = model.model(inputs)[:, -1:, :]
    return (model.model.embed_tokens.as_linear(hidden) if model.args.tie_word_embeddings
            else model.lm_head(hidden))[0, -1].astype(mx.float32)


def score_prompt(model, tokenizer, prompt, max_length=3072):
    from prompting import bounded_chat_tokens
    inputs = mx.array([bounded_chat_tokens(tokenizer,prompt,max_length=max_length)])
    labels = [tokenizer.encode(str(i), add_special_tokens=False) for i in (0, 1)]
    assert all(len(t) == 1 for t in labels)
    logits = next_logits(model, inputs)
    score = (logits[labels[1][0]] - logits[labels[0][0]]).item()
    del logits, inputs
    mx.clear_cache()
    return score


def score_batch(model, tokenizer, token_lists):
    # Right padding cannot affect earlier positions under the causal mask.
    lengths = [len(t) for t in token_lists]
    width = ((max(lengths)+255)//256)*256
    count = 2 if width>1536 else 4
    assert len(token_lists)<=count
    padded_lists=token_lists+[token_lists[-1]]*(count-len(token_lists))
    padded_lengths=lengths+[lengths[-1]]*(count-len(lengths))
    inputs = mx.array([t + [tokenizer.eos_token_id] * (width-len(t)) for t in padded_lists])
    hidden = model.model(inputs)[mx.arange(count), mx.array(padded_lengths)-1, :]
    logits = (model.model.embed_tokens.as_linear(hidden) if model.args.tie_word_embeddings
              else model.lm_head(hidden)).astype(mx.float32)
    labels = [tokenizer.encode(str(i), add_special_tokens=False)[0] for i in (0,1)]
    values = (logits[:,labels[1]]-logits[:,labels[0]]).tolist()
    del inputs, hidden, logits
    mx.clear_cache()
    return values[:len(token_lists)]


def generate_prompt(model, tokenizer, prompt, max_tokens=1024):
    from prompting import bounded_chat_tokens
    tokens = bounded_chat_tokens(tokenizer,prompt,max_length=2048)
    parts = []
    response = None
    for response in stream_generate(model, tokenizer, tokens, max_tokens=max_tokens,
                                    sampler=make_sampler(temp=0)):
        parts.append(response.text)
    mx.clear_cache()
    return ''.join(parts).strip(), response.finish_reason == 'length'
