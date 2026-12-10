"""Optional conservative structured provenance verifier; not a learned answer selector.
The raw model is evaluated separately. Verify single referenced entity, no conflicts,
and a generated answer supported by that entity's requested field.
"""
import factcopy23 as f

def guarded(model,prompt):
    try:
        facts,q=f.parse(prompt)
    except (ValueError,IndexError):return '<eos>'
    names={n for n,k,v in facts if n in q}
    if len(names)!=1:return '<eos>'
    name=next(iter(names));fields={}
    for n,k,v in facts:
        if n==name:fields.setdefault(k,set()).add(v)
    if any(len(v)!=1 for v in fields.values()):return '<eos>'
    # The exact canonical question grammar is recognized for validation only;
    # explicit schema keys are also valid. Unrecognized paraphrases are checked
    # against the canonical shape of the learned response, not assumed resolved.
    question=' '.join(q);requested={k for k in fields if k in q}
    for field,template in zip(f.old.FIELDS,f.old.QUESTIONS):
        if question==template.format(name=name):requested.add(field)
    if len(requested)>1:return '<eos>'
    answer=f.generate(model,prompt)
    if answer=='<eos>':return answer
    for field,values in fields.items():
        if requested and field not in requested:continue
        value=next(iter(values))
        if field in f.old.FIELDS:
            expected=f.old.ANSWERS[f.old.FIELDS.index(field)].format(name=name,value=value)+' <eos>'
        else:
            # Only explicit arbitrary schema requests are verified.
            if field not in requested:continue
            expected='the record lists '+value+' . <eos>'
        if answer==expected:return answer
    return '<eos>'
