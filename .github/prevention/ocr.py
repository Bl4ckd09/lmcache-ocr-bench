"""Guard ordinary Python socket use in the reviewed offline probes."""
import sys
import json
import ast
import glob
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace as NS
import uuid


def offline(event, args):
    if event in {'socket.connect', 'socket.bind', 'socket.sendto', 'socket.sendmsg',
                 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'}:
        raise PermissionError('offline source probe')


sys.addaudithook(offline)
mutant = sys.argv[1] == 'mutant'


def extract(path, names, owner=None, **bindings):
    tree = ast.parse(Path(path).read_text())
    if owner:
        tree, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner]
    body = []
    for name in names.split():
        node, = [n for n in tree.body if getattr(n, 'name', None) == name or
                 (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name)]
        if hasattr(node, 'decorator_list'):
            node.decorator_list = []
        body.append(node)
    scope = dict(os=os, re=re, json=json, glob=glob, time=time, uuid=uuid, **bindings)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    exec('from __future__ import annotations\n' + code, scope)
    return NS(**scope)


def ocr():
    recall = extract('src/lmcache_ocr/metrics.py', 'normalize_text key_field_recall').key_field_recall
    fields = {'total':'100.00', 'tax':'12.00'}
    return dict(conflict_rejected=recall('total: 100.00 tax: 12.00 total 300.00', fields) == .5,
                matching=recall('total 100.00 tax '+('0' if mutant else '12.00'), fields) == 1,
                swapped_rejected=recall('total 12.00 tax 100.00', fields) < 1)


result = ocr()
print(json.dumps(result, allow_nan=False))
