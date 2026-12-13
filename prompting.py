"""Bound the document before chat rendering, retaining the assistant prefix."""

def bounded_chat_tokens(tokenizer, prompt, max_length):
    def render(text):
        value=tokenizer.apply_chat_template([{'role':'user','content':text}],
            tokenize=False,add_generation_prompt=True)
        return tokenizer.encode(value,add_special_tokens=False)
    tokens=render(prompt)
    if len(tokens)<=max_length:return tokens
    begin=prompt.find('<DOCUMENT>')
    end=prompt.rfind('</DOCUMENT>')
    if begin>=0 and end>begin:
        prefix=prompt[:begin+len('<DOCUMENT>')]
        suffix=prompt[end:]
        document=prompt[begin+len('<DOCUMENT>'):end]
    else:
        prefix,suffix,document='','',prompt
    overhead=len(render(prefix+suffix))
    budget=max_length-overhead-8
    if budget<=0:raise ValueError('Instructions exceed context budget')
    content=tokenizer.encode(document,add_special_tokens=False)
    while budget>0:
        result=render(prefix+tokenizer.decode(content[:budget],skip_special_tokens=False)+suffix)
        if len(result)<=max_length:return result
        budget-=len(result)-max_length+4
    raise ValueError('Could not retain chat template within context budget')
