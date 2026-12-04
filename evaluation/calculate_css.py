#!/usr/bin/env python3
"""Code Smell Score (CSS) calculator for Java / C# model outputs.

Implements Eq.(1) of "On the Effectiveness of Training Data Optimization for
LLM-based Code Generation" (arXiv:2512.24570):

    CSS = max(0, 10 - 10 * (5.0*N_e + 1.0*N_w + 1.0*N_r + 1.0*N_c) / N_s)

The paper uses Pylint (Python). This script adapts the metric to:
  * Java : PMD 7  (categories mapped to error/warning/refactor/convention)
  * C#   : Roslyn analyzers run through the Roslyn API (roslyn_css/)
           (built-in CA/IDE analyzers; optionally StyleCop + Roslynator)

`dotnet build` reports no analyzer diagnostic at all once a single file has a
compile error, and method-level snippets almost always have one (unresolved
project types). The C# analyzers are therefore run directly, one compilation
per sample, with the same analyzers and options that `dotnet build` would use.

Language selection: evaluation task == "CTrans" -> C#, otherwise Java
(for a cross-task directory "{eval}_ft-{ft}" the evaluation task is {eval}).

Usage (from the package root):
    python -m evaluation.calculate_css CRF
    python -m evaluation.calculate_css CTrans_ft-CRF

Reads every JSON under results/{dir}/codebleu_score/ and writes results
with the same file name and structure (with a "code_smell_score" block in
place of "codebleu") to results/{dir}/code_smell_score/.
Tools used for the paper: PMD 7.25.0 (quickstart ruleset) and .NET SDK 8 with
StyleCop.Analyzers 1.2.0-beta.556 and Roslynator.Analyzers 4.12.9.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from common.config import RESULTS_DIR
from common.results import TEXT_KEYS, codebleu_files
from common.treesitter import get_parser, language_of

DOTNET = os.environ.get("DOTNET_PATH", "dotnet")

# ----------------------------------------------------------------------------
# CSS weights (paper Sec. 3.5, following Pylint defaults)
# ----------------------------------------------------------------------------
W_ERROR, W_WARNING, W_REFACTOR, W_CONVENTION = 5.0, 1.0, 1.0, 1.0

# ----------------------------------------------------------------------------
# Java (PMD) configuration
# ----------------------------------------------------------------------------
# PMD ruleset category -> Pylint-like category.
# Note: only the "error" class changes the score (weight 5.0); the
# warning/refactor/convention split (all weight 1.0) affects reporting only.
PMD_CATEGORY_MAP = {
    "Error Prone": "error",
    "Security": "error",
    "Multithreading": "warning",
    "Performance": "warning",
    "Best Practices": "warning",
    "Design": "refactor",
    "Code Style": "convention",
    "Documentation": "convention",
}
PMD_DEFAULT_RULESET = "rulesets/java/quickstart.xml"

# Rules that fire because we wrap a lone method in a dummy class,
# not because of the code itself.
PMD_WRAPPER_ARTIFACT_RULES = {
    "NoPackage",
    "UnusedPrivateMethod",
    "ClassNamingConventions",
    "AtLeastOneConstructor",
    "UseUtilityClass",
    "HideUtilityClassConstructor",
    "CommentRequired",
}
# Rules that fire on abstracted identifiers (TYPE_1, VAR_1, METHOD_1 ...)
# of the Tufano-style datasets. Excluded by default; keep with
# --keep-naming-rules when analysing concrete (non-abstracted) code.
PMD_NAMING_RULES = {
    "MethodNamingConventions",
    "LocalVariableNamingConventions",
    "FormalParameterNamingConventions",
    "FieldNamingConventions",
}

# ----------------------------------------------------------------------------
# C# (Roslyn) configuration
# ----------------------------------------------------------------------------
# Diagnostic id prefix -> category (compiler CSxxxx diagnostics are not
# counted: method-level snippets cannot resolve project types; true syntax
# errors are caught by the tree-sitter parse check instead).
CSHARP_PREFIX_MAP = [
    ("SYSLIB", "warning"),
    ("RCS", "refactor"),      # Roslynator
    ("SA", "convention"),     # StyleCop
    ("IDE", "convention"),    # built-in code-style analyzers
    ("CA", "warning"),        # built-in .NET analyzers
]

CSPROJ_TEMPLATE = """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net8.0</TargetFramework>
    <OutputType>Library</OutputType>
    <Nullable>disable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <EnableNETAnalyzers>true</EnableNETAnalyzers>
    <AnalysisLevel>latest-all</AnalysisLevel>
    <EnforceCodeStyleInBuild>true</EnforceCodeStyleInBuild>
    <GenerateDocumentationFile>false</GenerateDocumentationFile>
    <NoWarn>CS8019</NoWarn>
  </PropertyGroup>
{packages}
</Project>
"""
CSPROJ_EXTERNAL_PACKAGES = """  <ItemGroup>
    <PackageReference Include="StyleCop.Analyzers" Version="1.2.0-beta.556">
      <PrivateAssets>all</PrivateAssets>
    </PackageReference>
    <PackageReference Include="Roslynator.Analyzers" Version="4.12.9">
      <PrivateAssets>all</PrivateAssets>
    </PackageReference>
  </ItemGroup>
"""
# StyleCop rules that fire on the wrapper class / missing file headers etc.
CSHARP_WRAPPER_ARTIFACT_RULES = {
    "SA1600",  # elements should be documented
    "SA1601", "SA1602",
    "SA1633",  # file should have header
    "SA1649",  # file name should match first type name (we do match, but keep safe)
    "CA1050",  # declare types in namespaces
    "RCS1110",  # declare type inside namespace (same as CA1050)
    "CA1812",  # avoid uninstantiated internal classes
    "IDE0040",  # accessibility modifiers (wrapper)
}

# Rules that only look at whitespace and line breaks. The code of the code
# translation dataset is a single whitespace-normalised line
# ("Foo(){return x;}"), so these fire on every sample (reference included) and
# say nothing about the code itself. Excluded by default, like the PMD naming
# rules above; keep with --keep-format-rules when analysing formatted code.
CSHARP_FORMAT_RULES = (
    {"IDE0055"}                                 # formatting
    | {f"IDE{n}" for n in range(2000, 2007)}    # blank lines / line placement
    | {f"SA{n}" for n in range(1000, 1029)}     # StyleCop spacing rules
    | {f"SA{n}" for n in range(1500, 1521)}     # StyleCop layout rules
    | {"SA1107", "SA1110", "SA1111", "SA1112", "SA1113", "SA1114", "SA1115",
       "SA1116", "SA1117", "SA1118", "SA1127", "SA1128", "SA1136"}  # line placement
)

ROSLYN_TOOL_SRC = Path(__file__).resolve().parent / "roslyn_css"

# ----------------------------------------------------------------------------
# tree-sitter: parse check + statement counting
# ----------------------------------------------------------------------------
JAVA_EXTRA_STATEMENT_TYPES = {
    "local_variable_declaration", "switch_expression",
    "method_declaration", "constructor_declaration", "field_declaration",
    "explicit_constructor_invocation",
}
CSHARP_EXTRA_STATEMENT_TYPES = {
    "method_declaration", "constructor_declaration", "field_declaration",
    "property_declaration", "local_function_statement",
}


def count_statements(root, language: str) -> int:
    extra = (JAVA_EXTRA_STATEMENT_TYPES if language == "java"
             else CSHARP_EXTRA_STATEMENT_TYPES)
    count = 0
    stack = [root]
    while stack:
        node = stack.pop()
        t = node.type
        if (t.endswith("_statement") and t != "empty_statement") or t in extra:
            count += 1
        stack.extend(node.children)
    return max(count, 1)


def wrap_code(code: str, language: str, idx: int) -> str:
    name = f"S{idx}"
    if language == "java":
        return f"class {name} {{\n{code}\n}}\n"
    return f"public class {name} {{\n{code}\n}}\n"


def analyze_syntax(samples, field, language, parser):
    """Returns {id: {'parse_error': bool, 'n_statements': int, 'code': wrapped}}"""
    info = {}
    for s in samples:
        idx = s["id"]
        code = s.get(field) or ""
        wrapped = wrap_code(code, language, idx)
        is_wrapped = True
        tree = parser.parse(wrapped.encode("utf8"))
        parse_error = tree.root_node.has_error
        if parse_error:
            # maybe the snippet is already a full class / compilation unit
            tree2 = parser.parse(code.encode("utf8"))
            if not tree2.root_node.has_error and code.strip():
                wrapped, tree, parse_error, is_wrapped = code, tree2, False, False
        info[idx] = {
            "parse_error": parse_error,
            "n_statements": count_statements(tree.root_node, language),
            "code": wrapped,
            "raw": code,
            "wrapped": is_wrapped,
        }
    return info


# ----------------------------------------------------------------------------
# Java: PMD
# ----------------------------------------------------------------------------
def run_pmd(src_dir, pmd_bin, ruleset, threads):
    report = Path(src_dir) / "_pmd_report.json"
    cmd = [pmd_bin, "check", "-d", str(src_dir), "-R", ruleset,
           "-f", "json", "-r", str(report), "--no-progress",
           "--threads", str(threads)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    # PMD exit code 4 = violations found (normal); 0 = clean
    if proc.returncode not in (0, 4) and not report.exists():
        sys.exit(f"PMD failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}")
    with open(report, encoding="utf8") as f:
        return json.load(f)


def collect_java_violations(pmd_report, excluded_rules):
    per_file, details = {}, {}
    for f in pmd_report.get("files", []):
        stem = Path(f["filename"]).stem  # "S123"
        idx = int(stem[1:])
        cats = {"error": 0, "warning": 0, "refactor": 0, "convention": 0}
        dets = []
        for v in f.get("violations", []):
            if v["rule"] in excluded_rules:
                continue
            cat = PMD_CATEGORY_MAP.get(v["ruleset"], "warning")
            cats[cat] += 1
            dets.append({"rule": v["rule"], "ruleset": v["ruleset"],
                         "category": cat, "line": v["beginline"],
                         "message": v["description"]})
        per_file[idx] = cats
        details[idx] = dets
    parse_failed = set()
    for pe in pmd_report.get("processingErrors", []):
        stem = Path(pe["filename"]).stem
        if stem.startswith("S") and stem[1:].isdigit():
            parse_failed.add(int(stem[1:]))
    return per_file, details, parse_failed


# ----------------------------------------------------------------------------
# C#: Roslyn analyzers run through the Roslyn API (roslyn_css/)
# ----------------------------------------------------------------------------
def _dotnet(cmd, cwd, what):
    proc = subprocess.run([DOTNET] + cmd, capture_output=True, text=True, cwd=cwd)
    out = proc.stdout + "\n" + proc.stderr
    if "error NU" in out or "error MSB" in out:
        sys.exit(f"{what} failed (NuGet unreachable? try "
                 "--no-external-analyzers):\n" + out[-3000:])
    return proc.returncode, out


class RoslynRunner:
    """Runs the C# analyzers on snippets that do not compile.

    Set up once per run:
      1. build the tool in roslyn_css/ (into a temporary directory);
      2. build a one-file probe project with the analyzer settings below and
         take the csc command line from the build log, so that the tool uses
         exactly the analyzers, analyzer configs, references and options that
         `dotnet build` would use.
    Results are cached by code text: the same prediction appears in many
    result files.
    """

    def __init__(self, external_analyzers, threads):
        self._tmp = tempfile.TemporaryDirectory(prefix="css_roslyn_")
        root = Path(self._tmp.name)
        self.threads = threads
        self.cache = {}
        self._batch = 0

        tool_src = root / "tool_src"
        shutil.copytree(ROSLYN_TOOL_SRC, tool_src,
                        ignore=shutil.ignore_patterns("bin", "obj"))
        rc, out = _dotnet(["build", "RoslynCss.csproj", "-c", "Release",
                           "-o", str(root / "tool"), "-nologo", "-v", "quiet"],
                          tool_src, "building roslyn_css")
        self.tool = root / "tool" / "RoslynCss.dll"
        if rc != 0 or not self.tool.exists():
            sys.exit("building roslyn_css failed:\n" + out[-3000:])

        self.project = root / "probe"
        self.project.mkdir()
        packages = CSPROJ_EXTERNAL_PACKAGES if external_analyzers else ""
        (self.project / "Css.csproj").write_text(
            CSPROJ_TEMPLATE.format(packages=packages), encoding="utf8")
        # Raise every enabled analyzer diagnostic to 'warning' so that
        # suggestion/info-level smells are reported too (analogous to Pylint
        # reporting all message categories).
        editorconfig = ["root = true", "", "[*.cs]",
                        "dotnet_analyzer_diagnostic.severity = warning"]
        editorconfig += [f"dotnet_diagnostic.{r}.severity = none"
                         for r in sorted(CSHARP_WRAPPER_ARTIFACT_RULES)]
        (self.project / ".editorconfig").write_text(
            "\n".join(editorconfig) + "\n", encoding="utf8")
        (self.project / "Probe.cs").write_text(
            "public class Probe {\npublic int F(){return 1;}\n}\n", encoding="utf8")
        rc, out = _dotnet(["build", "Css.csproj", "-v", "detailed", "-nologo",
                           "-p:WarningLevel=9999"], self.project, "dotnet build")
        m = re.search(r'csc\.dll"?[ \t]+(/.*)$', out, re.M)
        if rc != 0 or m is None:
            sys.exit("could not get the csc command line from the probe "
                     "build:\n" + out[-3000:])
        self.csc_args = self.project / "csc_args.txt"
        self.csc_args.write_text(m.group(1), encoding="utf8")

    def analyze(self, syntax):
        """{id: [(rule, line, col, severity), ...]} for every parsable sample."""
        key_of = {idx: (si["raw"], si["wrapped"])
                  for idx, si in syntax.items() if not si["parse_error"]}
        todo = {}                       # cache key -> sample id that represents it
        for idx, key in key_of.items():
            if key not in self.cache:
                todo.setdefault(key, idx)
        if todo:
            self._batch += 1
            src = self.project / f"src_{self._batch}"   # under .editorconfig
            src.mkdir()
            for idx in todo.values():
                (src / f"S{idx}.cs").write_text(syntax[idx]["code"], encoding="utf8")
            report = src / "_report.json"
            rc, out = _dotnet([str(self.tool), str(self.csc_args), str(self.project),
                               str(src), str(report), str(self.threads)],
                              self.project, "roslyn_css")
            if rc != 0 or not report.exists():
                sys.exit(f"roslyn_css failed (exit {rc}):\n" + out[-3000:])
            with open(report, encoding="utf8") as f:
                data = json.load(f)
            if data["analyzer_load_failures"]:
                sys.exit("analyzers failed to load:\n"
                         + "\n".join(data["analyzer_load_failures"]))
            for key, idx in todo.items():
                code = syntax[idx]["code"]
                # the wrapper class occupies the first and the last line;
                # whatever is reported there is about the wrapper, not the code
                wrapper_lines = {1, code.count("\n")} if key[1] else set()
                diags = set()           # set: analyzers sometimes report twice
                for d in data["files"][f"S{idx}"]["diagnostics"]:
                    if d["sev"] not in ("warning", "error"):
                        continue        # hidden/info are not shown by dotnet build
                    if d["fade"]:
                        # IDE analyzers report the places to grey out in the
                        # editor as extra diagnostics with the same id (e.g.
                        # three IDE0017 for one object initialisation); count
                        # the finding once
                        continue
                    if d["line"] in wrapper_lines:
                        continue
                    diags.add((d["id"], d["line"], d["col"], d["sev"]))
                self.cache[key] = sorted(diags, key=lambda d: (d[1], d[2], d[0]))
            shutil.rmtree(src)
        return {idx: self.cache[key] for idx, key in key_of.items()}


def collect_csharp_violations(diagnostics, sample_ids, excluded_rules):
    per_file = {i: {"error": 0, "warning": 0, "refactor": 0, "convention": 0}
                for i in sample_ids}
    details = {i: [] for i in sample_ids}
    for idx, diags in diagnostics.items():
        seen = set()
        for diag_id, line, col, sev in diags:
            if (diag_id, line, col) in seen:
                continue
            seen.add((diag_id, line, col))
            if diag_id.startswith("CS") or diag_id in excluded_rules:
                continue               # compiler diagnostics are not counted (see header)
            if sev == "error":
                cat = "error"
            else:
                cat = next((c for p, c in CSHARP_PREFIX_MAP
                            if diag_id.startswith(p)), "warning")
            per_file[idx][cat] += 1
            details[idx].append({"rule": diag_id, "category": cat,
                                 "line": line, "severity": sev})
    return per_file, details


# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
def css_value(cats, n_statements):
    penalty = (W_ERROR * cats["error"] + W_WARNING * cats["warning"] +
               W_REFACTOR * cats["refactor"] + W_CONVENTION * cats["convention"])
    return max(0.0, 10.0 - 10.0 * penalty / n_statements)


def process_file(input_path, out_path, language, parser, args, roslyn=None):
    with open(input_path, encoding="utf8") as f:
        data = json.load(f)
    samples = data["samples"][: args.limit]

    syntax = analyze_syntax(samples, args.field, language, parser)

    extra_excl = {r.strip() for r in args.exclude_rules.split(",") if r.strip()}
    if language == "java":
        excluded = PMD_WRAPPER_ARTIFACT_RULES | extra_excl
        if not args.keep_naming_rules:
            excluded |= PMD_NAMING_RULES
        with tempfile.TemporaryDirectory(prefix="css_") as tmp:
            for idx, si in syntax.items():
                if not si["parse_error"]:
                    (Path(tmp) / f"S{idx}.java").write_text(
                        si["code"], encoding="utf8")
            report = run_pmd(tmp, args.pmd_path, args.ruleset, args.threads)
        per_file, details, pmd_failed = collect_java_violations(report, excluded)
        for idx in pmd_failed:
            syntax[idx]["parse_error"] = True
    else:
        excluded = CSHARP_WRAPPER_ARTIFACT_RULES | extra_excl
        if not args.keep_format_rules:
            excluded |= CSHARP_FORMAT_RULES
        per_file, details = collect_csharp_violations(
            roslyn.analyze(syntax), list(syntax.keys()), excluded)

    out_samples, css_sum = [], 0.0
    totals = {"error": 0, "warning": 0, "refactor": 0, "convention": 0}
    n_parse_errors = 0
    for s in samples:
        idx = s["id"]
        si = syntax[idx]
        cats = per_file.get(
            idx, {"error": 0, "warning": 0, "refactor": 0, "convention": 0})
        if si["parse_error"]:
            n_parse_errors += 1
            css = 0.0
        else:
            css = css_value(cats, si["n_statements"])
        css_sum += css
        for k in totals:
            totals[k] += cats[k]
        row = dict(s) if args.keep_text else {k: v for k, v in s.items() if k not in TEXT_KEYS}
        row.update({"css": round(css, 4), "parse_error": si["parse_error"],
                    "n_statements": si["n_statements"], **cats})
        if args.keep_details:
            row["violations"] = details.get(idx, [])
        out_samples.append(row)

    n = len(samples)
    score_block = {
        "css": round(css_sum / n, 4) if n else None,
        "num_samples": n,
        "num_parse_errors": n_parse_errors,
        "total_violations": totals,
        "language": language,
        "field": args.field,
        "tool": ("PMD 7 / " + args.ruleset) if language == "java"
                else ("Roslyn analyzers"
                      + ("" if args.no_external_analyzers
                         else " + StyleCop + Roslynator")),
        "excluded_rules": sorted(excluded),
        "weights": {"error": W_ERROR, "warning": W_WARNING,
                    "refactor": W_REFACTOR, "convention": W_CONVENTION},
    }

    # Same structure as the input file: "codebleu" -> "code_smell_score",
    # everything else (timestamp, config, ...) kept in place.
    out_data = {}
    replaced = False
    for key, value in data.items():
        if key == "codebleu":
            out_data["code_smell_score"] = score_block
            replaced = True
        elif key == "samples":
            out_data["samples"] = out_samples
        else:
            out_data[key] = value
    if not replaced:
        out_data = {"code_smell_score": score_block, **out_data}
        out_data["samples"] = out_samples

    with open(out_path, "w", encoding="utf8") as f:
        json.dump(out_data, f, ensure_ascii=False, indent=2)
    print(f"{input_path.name}: CSS = {score_block['css']} "
          f"(n={n}, parse_errors={n_parse_errors}) -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("result_dir", help="directory under results/, e.g. CRF or CTrans_ft-CRF")
    ap.add_argument("--field", default="prediction",
                    help="which sample field to score (default: prediction)")
    ap.add_argument("--pmd-path", default=os.environ.get("PMD_PATH", "pmd"),
                    help="path to the PMD executable (or set PMD_PATH)")
    ap.add_argument("--ruleset", default=PMD_DEFAULT_RULESET,
                    help=f"PMD ruleset (default: {PMD_DEFAULT_RULESET})")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--keep-format-rules", action="store_true",
                    help="C#: do not exclude whitespace/line-break rules (use "
                         "for code that is not whitespace-normalised)")
    ap.add_argument("--keep-naming-rules", action="store_true",
                    help="do not exclude PMD naming rules (use for concrete, "
                         "non-abstracted code)")
    ap.add_argument("--exclude-rules", default="",
                    help="extra comma-separated rule names/ids to exclude")
    ap.add_argument("--no-external-analyzers", action="store_true",
                    help="C#: use only SDK built-in analyzers (no NuGet needed)")
    ap.add_argument("--keep-text", action="store_true",
                    help="also copy input/reference/prediction")
    ap.add_argument("--keep-details", action="store_true",
                    help="store every violation per sample in the output")
    ap.add_argument("--limit", type=int, default=None,
                    help="only score the first N samples (debug)")
    args = ap.parse_args()

    language = language_of(args.result_dir)
    parser = get_parser(language)

    # fail fast if the required analyzer toolchain is missing
    if language == "java":
        if shutil.which(args.pmd_path) is None:
            sys.exit(f"PMD not found ('{args.pmd_path}').\n"
                     "Install PMD 7 and set PMD_PATH or --pmd-path, e.g.:\n"
                     "  npm install -g pmd-bin   # bundles its own JRE\n"
                     "  export PMD_PATH=$(npm root -g)/pmd-bin/dist/pmd-bin/bin/pmd")
    else:
        if shutil.which(DOTNET) is None:
            sys.exit(f"dotnet not found ('{DOTNET}'). Install .NET SDK 8, e.g.:\n"
                     "  sudo apt-get install -y dotnet-sdk-8.0\n"
                     "or without sudo:\n"
                     "  curl -sSL https://dot.net/v1/dotnet-install.sh | "
                     "bash -s -- --channel 8.0\n"
                     "  export DOTNET_ROOT=$HOME/.dotnet PATH=$HOME/.dotnet:$PATH")

    files = codebleu_files(args.result_dir)
    if not files:
        sys.exit(f"no JSON files in results/{args.result_dir}/codebleu_score")
    out_dir = RESULTS_DIR / args.result_dir / "code_smell_score"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} file(s) in results/{args.result_dir} [{language}]")

    roslyn = (RoslynRunner(not args.no_external_analyzers, args.threads)
              if language == "csharp" else None)
    for input_path in files:
        process_file(input_path, out_dir / input_path.name,
                     language, parser, args, roslyn)


if __name__ == "__main__":
    main()