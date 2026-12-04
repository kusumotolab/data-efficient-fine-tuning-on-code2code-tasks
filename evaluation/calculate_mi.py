#!/usr/bin/env python3
"""Compute the Maintainability Index (MI) of generated Java / C# code.

MI follows Eq.(2) of Kuang et al. (2025), "On the Effectiveness of Training
Data Optimization for LLM-based Code Generation" (arXiv:2512.24570):

    MI = max(0, 100 * (171 - w_HV*ln(HV) - w_CC*CC - w_LOC*ln(LOC)) / 171)

with w_HV=5.2, w_CC=0.23, w_LOC=16.2 (Hericko & Sumak, 2023), so that the
score is normalised to [0, 100] and larger is better.

The three components are computed from a tree-sitter parse tree, so the same
counting rules apply to both Java and C#:
  * HV  (Halstead Volume)      = N * log2(n), N = N1+N2, n = n1+n2
  * CC  (Cyclomatic Complexity)= 1 + #decision points
  * LOC (Lines of Code)        = physical lines that contain >=1 real token
                                 (blank and comment-only lines excluded)

Reads  results/{dir}/codebleu_score/*.json
Writes results/{dir}/mi_score/*.json

The output JSON mirrors the CodeBLEU file: it keeps ``timestamp`` / ``config``
/ ``samples`` and stores the averaged MI (plus its component averages) in a
top-level ``mi`` block, in the same shape as the ``codebleu`` block. The
``codebleu`` scores (top-level block and per-sample values) are NOT copied
into the MI file.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from common.config import RESULTS_DIR
from common.results import (CODEBLEU_SAMPLE_KEYS, codebleu_files, extract_code, load_samples,
                            write_metric_file)
from common.treesitter import get_parser, language_of

# --------------------------------------------------------------------------
# MI coefficients (Eq. 2)
# --------------------------------------------------------------------------
W_HV = 5.2
W_CC = 0.23
W_LOC = 16.2
MI_CONST = 171.0

# --------------------------------------------------------------------------
# tree-sitter helpers
# --------------------------------------------------------------------------
COMMENT_TYPES = {
    "comment", "line_comment", "block_comment",
    "documentation_comment", "doc_comment",
}

# leaves that must be counted as *operands* even though they are anonymous
VALUE_KEYWORDS = {"true", "false", "null", "this", "super", "base"}
TYPE_KEYWORDS = {
    # java
    "int", "long", "short", "byte", "char", "float", "double", "boolean",
    "void", "var",
    # c#
    "string", "object", "bool", "decimal", "sbyte", "uint", "ulong",
    "ushort", "nint", "nuint", "dynamic",
}
OPERAND_NAMED_TYPES = {
    "predefined_type", "string_content", "string_fragment",
    "escape_sequence", "interpolation_text",
}

# nodes that add one decision point to the cyclomatic complexity
JAVA_CC_TYPES = {
    "if_statement", "while_statement", "do_statement",
    "for_statement", "enhanced_for_statement",
    "catch_clause", "ternary_expression",
}
CSHARP_CC_TYPES = {
    "if_statement", "while_statement", "do_statement",
    "for_statement", "foreach_statement", "for_each_statement",
    "catch_clause", "catch_filter_clause", "when_clause",
    "conditional_expression", "conditional_access_expression",
    "switch_expression_arm",
}
# binary operators that introduce an extra path
SHORT_CIRCUIT_OPS = {"&&", "||", "??", "and", "or"}


def iter_nodes(root):
    """Depth-first walk over every node (named and anonymous)."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def iter_tokens(root):
    """Depth-first walk over every leaf token, skipping comments."""
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in COMMENT_TYPES:
            continue
        if node.child_count == 0:
            yield node
        else:
            stack.extend(reversed(node.children))


def node_text(node, src: bytes) -> str:
    return src[node.start_byte:node.end_byte].decode("utf-8", "replace")


# --------------------------------------------------------------------------
# metric computation
# --------------------------------------------------------------------------
def _is_operand(node, text: str) -> bool:
    ttype = node.type
    if ttype in VALUE_KEYWORDS or text in VALUE_KEYWORDS:
        return True
    if text in TYPE_KEYWORDS:
        return True
    if node.is_named:
        if "identifier" in ttype or "literal" in ttype:
            return True
        if ttype in OPERAND_NAMED_TYPES:
            return True
    return False


def halstead_volume(root, src: bytes):
    """Return (HV, n1, n2, N1, N2)."""
    operators, operands = {}, {}
    for tok in iter_tokens(root):
        text = node_text(tok, src)
        if not text.strip():
            continue
        if _is_operand(tok, text):
            operands[text] = operands.get(text, 0) + 1
        else:
            key = tok.type if not tok.is_named else text
            operators[key] = operators.get(key, 0) + 1

    n1, n2 = len(operators), len(operands)
    big_n1, big_n2 = sum(operators.values()), sum(operands.values())
    vocabulary = n1 + n2
    length = big_n1 + big_n2
    volume = length * math.log2(vocabulary) if vocabulary > 0 else 0.0
    return volume, n1, n2, big_n1, big_n2


def cyclomatic_complexity(root, src: bytes, language: str) -> int:
    """1 + number of decision points."""
    cc_types = JAVA_CC_TYPES if language == "java" else CSHARP_CC_TYPES
    complexity = 1
    for node in iter_nodes(root):
        ttype = node.type
        if ttype in cc_types:
            complexity += 1
        elif ttype == "case" and node.child_count == 0:
            # 'case' keyword of a switch label ('default' is not a decision)
            complexity += 1
        elif ttype in ("binary_expression", "boolean_expression"):
            op = node.child_by_field_name("operator")
            if op is not None and node_text(op, src) in SHORT_CIRCUIT_OPS:
                complexity += 1
    return complexity


def lines_of_code(root, src: bytes) -> int:
    """Physical lines holding at least one non-comment token."""
    lines = set()
    for tok in iter_tokens(root):
        if not node_text(tok, src).strip():
            continue
        for row in range(tok.start_point[0], tok.end_point[0] + 1):
            lines.add(row)
    return len(lines)


def maintainability_index(hv: float, cc: int, loc: int) -> float:
    """Eq. (2): normalised MI in [0, 100]."""
    hv = max(hv, 1.0)      # ln(1) = 0 -> no contribution instead of -inf
    loc = max(loc, 1)
    raw = MI_CONST - W_HV * math.log(hv) - W_CC * cc - W_LOC * math.log(loc)
    return max(0.0, 100.0 * raw / MI_CONST)


def score_code(code: str, language: str, parser):
    """Return a dict of MI and its components for one code snippet."""
    if not code or not code.strip():
        return {"mi": 0.0, "hv": 0.0, "cc": 0, "loc": 0,
                "n1": 0, "n2": 0, "N1": 0, "N2": 0,
                "parsed": False, "error": "empty"}

    src = code.encode("utf-8")
    tree = parser.parse(src)
    root = tree.root_node

    hv, n1, n2, big_n1, big_n2 = halstead_volume(root, src)
    cc = cyclomatic_complexity(root, src, language)
    loc = lines_of_code(root, src)

    if loc == 0:
        return {"mi": 0.0, "hv": 0.0, "cc": 0, "loc": 0,
                "n1": 0, "n2": 0, "N1": 0, "N2": 0,
                "parsed": False, "error": "no token"}

    return {
        "mi": round(maintainability_index(hv, cc, loc), 4),
        "hv": round(hv, 4), "cc": cc, "loc": loc,
        "n1": n1, "n2": n2, "N1": big_n1, "N2": big_n2,
        "parsed": not root.has_error,
        "error": None,
    }


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------
def process_file(input_path: Path, output_path: Path, language: str,
                 parser, args) -> None:
    with input_path.open(encoding="utf-8") as fh:
        payload = json.load(fh)

    try:
        samples, key = load_samples(payload)
    except ValueError as exc:
        print(f"  skip {input_path.name}: {exc}")
        return

    if args.limit is not None:
        samples = samples[:args.limit]

    mi_values, hv_values, cc_values, loc_values = [], [], [], []
    n_invalid = 0

    for sample in samples:
        if not isinstance(sample, dict):
            continue
        code = extract_code(sample.get(args.field, ""), not args.no_strip_fences)
        result = score_code(code, language, parser)

        # drop CodeBLEU values from the sample: the MI file keeps only the
        # original data fields plus the MI score
        for ck in CODEBLEU_SAMPLE_KEYS:
            sample.pop(ck, None)

        sample["mi"] = result["mi"]
        if args.keep_details:
            sample["mi_details"] = {k: v for k, v in result.items() if k != "mi"}

        if result["loc"] == 0:
            n_invalid += 1
            if args.skip_invalid:
                continue
        mi_values.append(result["mi"])
        hv_values.append(result["hv"])
        cc_values.append(result["cc"])
        loc_values.append(result["loc"])

    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0

    # averaged MI block, mirroring the shape of the CodeBLEU block
    mi_block = {
        "mi": mean(mi_values),
        "halstead_volume": mean(hv_values),
        "cyclomatic_complexity": mean(cc_values),
        "loc": mean(loc_values),
    }

    write_metric_file(output_path, payload, samples, key, "mi", mi_block, args.keep_text)

    print(f"  {input_path.name}: MI={mi_block['mi']:.2f} "
          f"(n={len(mi_values)}, invalid={n_invalid}, "
          f"CC={mi_block['cyclomatic_complexity']:.2f}, "
          f"LOC={mi_block['loc']:.2f})")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--field", default="prediction",
                    help="which sample field to score (default: prediction)")
    ap.add_argument("--keep-details", action="store_true",
                    help="store HV / CC / LOC of every sample in the output")
    ap.add_argument("--skip-invalid", action="store_true",
                    help="exclude empty / untokenisable samples from the "
                         "average instead of counting them as MI=0")
    ap.add_argument("--no-strip-fences", action="store_true",
                    help="do not remove surrounding markdown code fences")
    ap.add_argument("--keep-text", action="store_true",
                    help="also copy input/reference/prediction")
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N samples (debug)")
    args = ap.parse_args()

    language = language_of(args.result_dir)   # the evaluation task decides the language
    try:
        parser = get_parser(language)
    except ImportError as exc:
        sys.exit(f"tree-sitter grammar missing ({exc}).\n"
                 "  pip install tree_sitter tree_sitter_java tree_sitter_c_sharp")

    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "mi_score"
    print(f"{len(files)} file(s) in results/{args.result_dir} [{language}]")

    for input_path in files:
        process_file(input_path, out_dir / input_path.name,
                     language, parser, args)


if __name__ == "__main__":
    main()