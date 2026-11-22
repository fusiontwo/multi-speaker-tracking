"""Read complete structured candidate descriptions without repairing semantics.

The paper specifies candidate realizability, not JSON syntax. Accept JSON or a
Python literal list (never eval), optionally one code fence. Object descriptions
must explicitly name the corresponding published choice in the original order.
Incomplete/reordered outputs and NONE still reject the branch.
"""
import ast
import json
import re


def parse(raw, count, choices):
    if not isinstance(raw, str) or len(raw)>16384 or len(choices)!=count:
        return None,'invalid_candidate_output'
    value=raw.strip()
    if value.startswith('```'):
        match=re.fullmatch(r'```(?:json|python)?\s*\n(.*?)\n```',value,flags=re.S)
        if match is None:return None,'invalid_candidate_fence'
        value=match[1]
    try:
        try:items=json.loads(value)
        except json.JSONDecodeError:items=ast.literal_eval(value)
    except (ValueError,SyntaxError,RecursionError,TypeError):
        return None,'invalid_candidate_structure'
    if not isinstance(items,list) or len(items)!=count:
        return None,'candidate_count_or_type'
    descriptions=[]
    for choice,item in zip(choices,items):
        if item is None or item=='NONE':return None,'candidate_maps_to_NONE'
        if isinstance(item,dict):
            if set(item)!={'sound','description'} or not isinstance(item['sound'],str):
                return None,'ambiguous_candidate_object'
            if item['sound'].strip().casefold()!=choice.strip().casefold():
                return None,'candidate_object_order_or_identity'
            item=item['description']
        if not isinstance(item,str) or not item.strip() or item=='NONE':
            return None,'invalid_candidate_description'
        descriptions.append(item)
    return descriptions,None
