"""tree-sitter parsers for Java and C# (works with the 0.21/0.22 and the 0.23+ APIs)."""
from __future__ import annotations

from common.config import eval_task_of


def language_of(result_dir: str) -> str:
    """'csharp' for code translation (the output is C#), 'java' otherwise."""
    return "csharp" if eval_task_of(result_dir) == "CTrans" else "java"


def get_parser(language: str):
    """Return a tree-sitter Parser for 'java' or 'csharp'."""
    from tree_sitter import Language, Parser

    if language == "java":
        import tree_sitter_java as ts_mod
        name = "java"
    else:
        import tree_sitter_c_sharp as ts_mod
        name = "c_sharp"

    raw = ts_mod.language()
    try:
        lang = Language(raw)            # tree-sitter >= 0.23
    except TypeError:
        lang = Language(raw, name)      # tree-sitter 0.21 / 0.22

    try:
        parser = Parser(lang)
    except TypeError:
        parser = Parser()
        try:
            parser.language = lang
        except AttributeError:
            parser.set_language(lang)
    return parser
