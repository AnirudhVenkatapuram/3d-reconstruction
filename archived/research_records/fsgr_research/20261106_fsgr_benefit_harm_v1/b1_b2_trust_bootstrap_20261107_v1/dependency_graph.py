"""Validate explicit hash-dependency edges; this does not discover implicit references."""

def validate(graph):
    if not isinstance(graph,dict) or set(graph)!={'nodes','edges'}:raise ValueError('graph schema')
    nodes=graph['nodes'];edges=graph['edges']
    if not isinstance(nodes,list) or not nodes or any(not isinstance(x,str) or not x for x in nodes) or len(nodes)!=len(set(nodes)):raise ValueError('node schema')
    if not isinstance(edges,list):raise ValueError('edges schema')
    seen=set();deps={n:set() for n in nodes}
    for edge in edges:
        if not isinstance(edge,list) or len(edge)!=2 or any(not isinstance(x,str) for x in edge):raise ValueError('edge schema')
        a,b=edge
        if a not in deps or b not in deps or (a,b) in seen:raise ValueError('unknown or duplicate edge')
        seen.add((a,b));deps[a].add(b)
    required={'bootstrap','launcher','authority','core','row_specs','contracts'}
    if not required.issubset(deps):raise ValueError('missing required node')
    if not {('bootstrap','launcher'),('launcher','authority'),('authority','core'),('authority','row_specs'),('authority','contracts')}.issubset(seen):raise ValueError('missing required dependency')
    marks={};ordered=[]
    def visit(n):
        if marks.get(n)==1:raise ValueError('dependency cycle')
        if marks.get(n)==2:return
        marks[n]=1
        for d in sorted(deps[n]):visit(d)
        marks[n]=2;ordered.append(n)
    for n in sorted(nodes):visit(n)
    return ordered
