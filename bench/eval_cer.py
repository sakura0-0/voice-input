#!/usr/bin/env python3
"""Compute character error rate (ignoring punctuation/space/case) between ref and hypothesis files or strings."""
import sys

def norm(s):
    return ''.join(c.lower() for c in s if c.isalnum())

def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]

if __name__ == '__main__':
    ref = open(sys.argv[1]).read()
    hyp = open(sys.argv[2]).read() if len(sys.argv) > 2 and sys.argv[2] != '-' else sys.stdin.read()
    r, h = norm(ref), norm(hyp)
    d = ed(r, h)
    print(f"ref_len={len(r)} hyp_len={len(h)} edits={d} CER={d/len(r):.4f}")
