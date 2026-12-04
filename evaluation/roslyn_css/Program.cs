// Run the Roslyn analyzers on code that has compile errors.
//
// `dotnet build` (csc) reports no analyzer diagnostic once there is a single compile error.
// Method-level snippets cannot resolve project types and almost always have one, so a
// Compilation is built per sample from the same arguments as csc (analyzers, analyzer configs,
// reference assemblies, options) and only the analyzers are run via CompilationWithAnalyzers.
//
// usage: RoslynCss <file with the csc arguments> <project directory> <directory of S*.cs> <output JSON> [parallelism]
using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Reflection;
using System.Text.Json;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;

if (args.Length < 4)
{
    Console.Error.WriteLine("usage: RoslynCss <csc-args-file> <project-dir> <src-dir> <out.json> [threads]");
    return 2;
}
string projectDir = Path.GetFullPath(args[1]);
string srcDir = Path.GetFullPath(args[2]);
string outPath = args[3];
int threads = args.Length > 4 ? int.Parse(args[4]) : Environment.ProcessorCount;

// ---- parse the csc arguments with the csc parser ----
var cscArgs = CommandLineParser.SplitCommandLineIntoArguments(File.ReadAllText(args[0]), removeHashComments: false);
var parsed = CSharpCommandLineParser.Default.Parse(cscArgs, projectDir, sdkDirectory: null);
foreach (var e in parsed.Errors.Where(e => e.Severity == DiagnosticSeverity.Error))
{
    Console.Error.WriteLine("cannot parse the csc arguments: " + e);
    return 2;
}

var references = parsed.MetadataReferences
    .Select(r => (MetadataReference)MetadataReference.CreateFromFile(r.Reference, r.Properties))
    .ToImmutableArray();

// ---- analyzers ----
var loadFailures = new ConcurrentBag<string>();
var loader = new Loader();
var analyzers = ImmutableArray.CreateBuilder<DiagnosticAnalyzer>();
foreach (var a in parsed.AnalyzerReferences)
{
    var path = Path.IsPathRooted(a.FilePath) ? a.FilePath : Path.Combine(projectDir, a.FilePath);
    var reference = new AnalyzerFileReference(Path.GetFullPath(path), loader);
    reference.AnalyzerLoadFailed += (_, ev) => loadFailures.Add($"{Path.GetFileName(path)}: {ev.ErrorCode} {ev.TypeName}");
    analyzers.AddRange(reference.GetAnalyzers(LanguageNames.CSharp));
}
if (analyzers.Count == 0)
{
    Console.Error.WriteLine("no analyzer could be loaded");
    return 2;
}

// ---- ids used to recognise auxiliary (fade-out) diagnostics ----
// IDE analyzers report, for one finding (e.g. IDE0017), the places to grey out in the editor as
// additional diagnostics with the same id. Their descriptor carries the Unnecessary tag, which
// the descriptors declared by the analyzer (SupportedDiagnostics) do not. Ids whose declared
// descriptors lack the tag are collected, and Unnecessary-tagged diagnostics with such an id are
// marked as auxiliary (rules whose finding itself is "unnecessary", e.g. IDE0005, are not affected).
var plainIds = new HashSet<string>();
foreach (var analyzer in analyzers)
{
    ImmutableArray<DiagnosticDescriptor> supported;
    try { supported = analyzer.SupportedDiagnostics; } catch { continue; }
    foreach (var d in supported)
        if (!d.CustomTags.Contains(WellKnownDiagnosticTags.Unnecessary)) plainIds.Add(d.Id);
}

// ---- analyzer configs (.editorconfig and .globalconfig) ----
var configs = parsed.AnalyzerConfigPaths.Select(p => AnalyzerConfig.Parse(File.ReadAllText(p), p)).ToList();
var configSet = AnalyzerConfigSet.Create(configs);
var globalOptions = configSet.GlobalConfigOptions;

// ---- syntax trees shared by every Compilation (GlobalUsings, AssemblyInfo ...; not Probe.cs) ----
var sharedTrees = new List<SyntaxTree>();
foreach (var f in parsed.SourceFiles)
{
    if (Path.GetFileName(f.Path) == "Probe.cs") continue;
    sharedTrees.Add(CSharpSyntaxTree.ParseText(SourceText.From(File.ReadAllText(f.Path), System.Text.Encoding.UTF8), parsed.ParseOptions, f.Path));
}

var files = Directory.GetFiles(srcDir, "S*.cs").OrderBy(f => f, StringComparer.Ordinal).ToArray();
var results = new ConcurrentDictionary<string, object>();

Parallel.ForEach(files, new ParallelOptions { MaxDegreeOfParallelism = threads }, file =>
{
    var tree = CSharpSyntaxTree.ParseText(SourceText.From(File.ReadAllText(file), System.Text.Encoding.UTF8), parsed.ParseOptions, file);
    var trees = sharedTrees.Append(tree).ToList();
    var perTree = trees.ToDictionary(t => t, t => configSet.GetOptionsForSourcePath(t.FilePath));

    var options = parsed.CompilationOptions
        .WithConcurrentBuild(false)
        .WithSyntaxTreeOptionsProvider(new TreeOptions(perTree, globalOptions));
    var compilation = CSharpCompilation.Create(parsed.CompilationName ?? "Css", trees, references, options);

    int compileErrors = compilation.GetDiagnostics()
        .Count(d => d.Severity == DiagnosticSeverity.Error && d.Location.GetLineSpan().Path == file);

    var analyzerOptions = new AnalyzerOptions(ImmutableArray<AdditionalText>.Empty, new ConfigOptions(perTree, globalOptions));
    var withAnalyzers = compilation.WithAnalyzers(analyzers.ToImmutable(),
        new CompilationWithAnalyzersOptions(analyzerOptions, onAnalyzerException: null,
            concurrentAnalysis: false, logAnalyzerExecutionTime: false, reportSuppressedDiagnostics: false));
    var diagnostics = withAnalyzers.GetAnalyzerDiagnosticsAsync().GetAwaiter().GetResult();

    var list = new List<object>();
    foreach (var d in diagnostics)
    {
        if (d.IsSuppressed) continue;
        var span = d.Location.GetLineSpan();
        if (span.Path != file) continue;   // diagnostics in generated files or without a location are not counted (as with dotnet build)
        list.Add(new
        {
            id = d.Id,
            sev = d.Severity.ToString().ToLowerInvariant(),
            line = span.StartLinePosition.Line + 1,
            col = span.StartLinePosition.Character + 1,
            fade = plainIds.Contains(d.Id) && d.Descriptor.CustomTags.Contains(WellKnownDiagnosticTags.Unnecessary),
        });
    }
    results[Path.GetFileNameWithoutExtension(file)] = new { compile_errors = compileErrors, diagnostics = list };
});

File.WriteAllText(outPath, JsonSerializer.Serialize(new
{
    n_analyzers = analyzers.Count,
    analyzer_load_failures = loadFailures.Distinct().OrderBy(s => s).ToArray(),
    files = results.OrderBy(kv => kv.Key, StringComparer.Ordinal).ToDictionary(kv => kv.Key, kv => kv.Value),
}));
return 0;

// ---- same behaviour as csc's CompilerSyntaxTreeOptionsProvider / CompilerAnalyzerConfigOptionsProvider ----
sealed class Loader : IAnalyzerAssemblyLoader
{
    public void AddDependencyLocation(string fullPath) { }
    public Assembly LoadFromPath(string fullPath) => Assembly.LoadFrom(fullPath);
}

sealed class TreeOptions : SyntaxTreeOptionsProvider
{
    private readonly Dictionary<SyntaxTree, AnalyzerConfigOptionsResult> _perTree;
    private readonly AnalyzerConfigOptionsResult _global;
    public TreeOptions(Dictionary<SyntaxTree, AnalyzerConfigOptionsResult> perTree, AnalyzerConfigOptionsResult global)
    { _perTree = perTree; _global = global; }

    public override GeneratedKind IsGenerated(SyntaxTree tree, CancellationToken cancellationToken)
    {
        if (_perTree.TryGetValue(tree, out var o) && o.AnalyzerOptions.TryGetValue("generated_code", out var v))
        {
            if (bool.TryParse(v, out var b)) return b ? GeneratedKind.MarkedGenerated : GeneratedKind.NotGenerated;
        }
        return GeneratedKind.Unknown;
    }

    public override bool TryGetDiagnosticValue(SyntaxTree tree, string diagnosticId, CancellationToken cancellationToken, out ReportDiagnostic severity)
    {
        if (_perTree.TryGetValue(tree, out var o)) return o.TreeOptions.TryGetValue(diagnosticId, out severity);
        severity = ReportDiagnostic.Default;
        return false;
    }

    public override bool TryGetGlobalDiagnosticValue(string diagnosticId, CancellationToken cancellationToken, out ReportDiagnostic severity)
        => _global.TreeOptions.TryGetValue(diagnosticId, out severity);
}

sealed class DictOptions : AnalyzerConfigOptions
{
    public static readonly DictOptions Empty = new(ImmutableDictionary.Create<string, string>(KeyComparer));
    private readonly ImmutableDictionary<string, string> _d;
    public DictOptions(ImmutableDictionary<string, string> d) { _d = d; }
    public override bool TryGetValue(string key, out string value) => _d.TryGetValue(key, out value);
    public override IEnumerable<string> Keys => _d.Keys;
}

sealed class ConfigOptions : AnalyzerConfigOptionsProvider
{
    private readonly Dictionary<SyntaxTree, AnalyzerConfigOptions> _perTree;
    public ConfigOptions(Dictionary<SyntaxTree, AnalyzerConfigOptionsResult> perTree, AnalyzerConfigOptionsResult global)
    {
        _perTree = perTree.ToDictionary(kv => kv.Key, kv => (AnalyzerConfigOptions)new DictOptions(kv.Value.AnalyzerOptions));
        GlobalOptions = new DictOptions(global.AnalyzerOptions);
    }
    public override AnalyzerConfigOptions GlobalOptions { get; }
    public override AnalyzerConfigOptions GetOptions(SyntaxTree tree) => _perTree.TryGetValue(tree, out var o) ? o : DictOptions.Empty;
    public override AnalyzerConfigOptions GetOptions(AdditionalText textFile) => DictOptions.Empty;
}
