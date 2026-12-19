"""Input-only, pre-packing decision. No outcomes, prediction values or feature attributions."""
from collections import Counter
from vault import need

def classes(keys):
    lookup={}
    return [lookup.setdefault(k,len(lookup)) for k in keys]

def route(groups,n):
    need(type(n) is int and 0<n<=16 and type(groups) is list and len(groups)==2*n and
         all(type(j) is int and 0<=j<2*n for j in groups) and groups==classes(groups),"INPUT_GROUPS")
    # Always keep original order. Eligible rows must have the SAME training projection inputs
    # on the endpoint and the canonical probe. Tie breaker = earliest stable roster member.
    same=[i for i in range(n) if groups[i]==groups[n+i]]
    if not same:return list(range(n))
    counts=Counter(groups[i] for i in same)
    stable=max(counts,key=counts.get)
    return [i for i in range(n) if groups[i]!=stable or groups[n+i]!=stable]
