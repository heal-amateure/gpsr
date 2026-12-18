using GPSR.Core;
using GPSR.Core.Algorithms;
using System.Globalization;
using System.Text;

namespace GPSR.Llm {

  // Text representation of RPN<Symbol> programs for the LLM, and the strict way back.
  //
  // Tokens (space separated, postfix):
  //   - input variable:        r          (coefficient 1)
  //   - weighted variable:     2.5*r      (one token: coefficient * variable)
  //   - constant:              3.14       (invariant culture, decimal point)
  //   - operator:              Function.Symbol of the selected nonterminals, e.g. + - * aq sin
  //
  // All constraints of the algorithm (allowed operators/variables, SymbolCount, NestingDepth)
  // are enforced locally; nothing the LLM returns is trusted.
  public sealed class RpnGrammar {
    public const double MaxAbsValue = 1e6;

    private readonly Dictionary<string, Function> operators;
    private readonly Dictionary<string, int> variableIndices;

    public IReadOnlyList<Function> Operators { get; }
    public IReadOnlyList<string> Variables { get; }
    public bool AllowConstants { get; }
    public int MaxSymbols { get; }
    public int MaxDepth { get; }          // leaves count as depth 1; int.MaxValue = unlimited
    public int EvaluationCapacity { get; }

    public RpnGrammar(IEnumerable<Function> operators, IReadOnlyDictionary<string, int> variableIndices,
                      bool allowConstants, int maxSymbols, int maxDepth, int evaluationCapacity) {
      Operators = operators.Distinct().ToList();
      this.operators = Operators.ToDictionary(o => o.Symbol, StringComparer.Ordinal);
      this.variableIndices = new Dictionary<string, int>(variableIndices, StringComparer.Ordinal);
      Variables = this.variableIndices.Keys.ToList();
      AllowConstants = allowConstants;
      MaxSymbols = maxSymbols;
      MaxDepth = maxDepth > 0 ? maxDepth : int.MaxValue;
      EvaluationCapacity = evaluationCapacity;

      foreach (var v in Variables) {
        if (this.operators.ContainsKey(v) || v.Contains('*') || v.Any(char.IsWhiteSpace) || IsNumber(v, out _))
          throw new ArgumentException($"Variable name '{v}' cannot be represented unambiguously as a token.");
      }
    }

    public static RpnGrammar FromAlgorithm(Algorithm alg) {
      var task = alg.Task ?? throw new InvalidOperationException("Algorithm has no task (call Fit first).");
      var inputs = task.InputVariables.ToDictionary(v => v, v => task.VariableIndices[v]);
      return new RpnGrammar(alg.Configuration.SelectedNonterminals, inputs,
        allowConstants: alg.Configuration.SelectedTerminals.Contains(Terminal.Constant),
        maxSymbols: alg.Configuration.SymbolCount, maxDepth: alg.Configuration.NestingDepth,
        evaluationCapacity: alg.DataRecord.RowCount);
    }

    // --- RPN<Symbol> -> text ---------------------------------------------------------------------

    public string Serialize(IEnumerable<Symbol> program) => string.Join(' ', program.Select(Serialize));

    public static string Serialize(Symbol s) => s.Type switch {
      SymbolType.Variable => s.Var.Coefficient == 1.0 ? s.Var.Name : $"{Format(s.Var.Coefficient)}*{s.Var.Name}",
      SymbolType.Constant => Format(s.Con.Value),
      _ => s.Opr.Symbol
    };

    // Short, culture-invariant number format; exact values do not matter since constants and
    // coefficients are re-optimized after injection.
    public static string Format(double value) => value.ToString("G5", CultureInfo.InvariantCulture);

    // --- text -> RPN<Symbol> ---------------------------------------------------------------------

    public bool TryParse(string text, out List<Symbol> symbols, out string error) {
      symbols = new List<Symbol>();
      error = "";
      if (string.IsNullOrWhiteSpace(text) || text.Length > 4000) { error = "empty or too long"; return false; }

      var tokens = Tokenize(text);
      if (tokens.Length > MaxSymbols) { error = $"{tokens.Length} symbols > limit {MaxSymbols}"; return false; }

      var depths = new Stack<int>();
      int constantCounter = 0;

      foreach (var token in tokens) {
        if (operators.TryGetValue(token, out var op)) {
          if (depths.Count < op.Arity) { error = $"operator '{token}' lacks operands"; return false; }
          int depth = 0;
          for (int k = 0; k < op.Arity; k++) depth = Math.Max(depth, depths.Pop());
          if (++depth > MaxDepth) { error = $"depth > limit {MaxDepth}"; return false; }
          depths.Push(depth);
          symbols.Add(new Symbol(op));
        } else if (variableIndices.TryGetValue(token, out int index)) {
          depths.Push(1);
          symbols.Add(new Symbol(new Variable(token, index, 1.0)));
        } else if (TryParseWeightedVariable(token, out var name, out var coefficient)) {
          depths.Push(1);
          symbols.Add(new Symbol(new Variable(name, variableIndices[name], coefficient)));
        } else if (IsNumber(token, out double value)) {
          if (!AllowConstants) { error = "constants are not allowed"; return false; }
          depths.Push(1);
          symbols.Add(new Symbol(new Constant($"c{++constantCounter}", value)));
        } else {
          error = $"unknown token '{token}'";
          return false;
        }
      }

      if (depths.Count != 1) { error = $"final stack size {depths.Count} instead of 1"; return false; }
      return true;
    }

    // Fresh program: no scores, no cached delegate, evaluation buffers sized for the data set.
    public RPN<Symbol> CreateProgram(IReadOnlyCollection<Symbol> symbols) =>
      new RPN<Symbol>(symbols, Math.Max(MaxSymbols, symbols.Count), EvaluationCapacity);

    public static string[] Tokenize(string text) =>
      text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    private bool TryParseWeightedVariable(string token, out string name, out double coefficient) {
      name = "";
      coefficient = 0;
      int star = token.IndexOf('*');
      if (star <= 0 || star == token.Length - 1 || token.IndexOf('*', star + 1) >= 0) return false;
      var left = token[..star];
      var right = token[(star + 1)..];
      // accept "2.5*r" as well as "r*2.5" (the format of Symbol.ToString)
      if (IsNumber(left, out coefficient) && variableIndices.ContainsKey(right)) { name = right; return true; }
      if (IsNumber(right, out coefficient) && variableIndices.ContainsKey(left)) { name = left; return true; }
      return false;
    }

    private static bool IsNumber(string token, out double value) =>
      double.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out value) &&
      double.IsFinite(value) && Math.Abs(value) <= MaxAbsValue;

    // --- structure analysis ----------------------------------------------------------------------

    // Normalized sub-formula patterns of one program: constants become "C", coefficients are
    // dropped, so "2.1*r 3 *" and "r 0.5 *" share the pattern "r C *". Only subtrees containing
    // at least one operator and at most maxSize symbols are reported.
    public static HashSet<string> Patterns(IEnumerable<Symbol> program, int maxSize) {
      var result = new HashSet<string>(StringComparer.Ordinal);
      var stack = new Stack<(string Text, int Size)>();

      foreach (var s in program) {
        if (s.Type == SymbolType.Operator) {
          int arity = s.Opr.Arity;
          if (stack.Count < arity) return result; // malformed program, stop silently
          var children = new (string Text, int Size)[arity];
          for (int k = arity - 1; k >= 0; k--) children[k] = stack.Pop();

          int size = 1 + children.Sum(c => c.Size);
          var text = new StringBuilder();
          foreach (var c in children) text.Append(c.Text).Append(' ');
          text.Append(s.Opr.Symbol);

          var node = (text.ToString(), size);
          if (size <= maxSize) result.Add(node.Item1);
          stack.Push(node);
        } else {
          stack.Push((s.Type == SymbolType.Constant ? "C" : s.Var.Name, 1));
        }
      }
      return result;
    }

    // Prompt section describing the grammar, generated from the algorithm's configuration.
    public string Describe() {
      var sb = new StringBuilder();
      sb.AppendLine("Encoding: postfix notation (RPN), tokens separated by single spaces; \"a b -\" means a - b.");
      sb.AppendLine($"Variables: {string.Join(", ", Variables)}. A variable may carry a coefficient written as ONE token, e.g. 2.5*{Variables.FirstOrDefault() ?? "x"}.");
      sb.AppendLine(AllowConstants
        ? $"Constants: finite decimal numbers with '.' as decimal separator, |value| <= {MaxAbsValue:G0}."
        : "Constants: NOT allowed.");
      sb.AppendLine("Operators (ONLY these):");
      foreach (var op in Operators) sb.AppendLine($"  {op.Symbol}  arity {op.Arity}: {Explain(op)}");
      sb.AppendLine($"Limits: at most {MaxSymbols} tokens" +
                    (MaxDepth == int.MaxValue ? "" : $", expression depth at most {MaxDepth} (a leaf has depth 1)") +
                    "; the final stack must hold exactly one value.");
      return sb.ToString();
    }

    private static string Explain(Function op) => op.Symbol switch {
      "+" => "a b + = a + b",
      "-" => "a b - = a - b",
      "*" => "a b * = a * b",
      "/" => "a b / = a / b",
      "pd" => "a b pd = a / b, protected (1 if b = 0)",
      "aq" => "a b aq = a / sqrt(1 + b^2) (analytic quotient)",
      "sin" => "a sin = sin(a)",
      "cos" => "a cos = cos(a)",
      "tan" => "a tan = tan(a)",
      "tanh" => "a tanh = tanh(a)",
      "log" => "a log = ln(a)",
      "plog" => "a plog = ln(a) if a > 0, else 0",
      "exp" => "a exp = e^a",
      "pexp" => "a pexp = e^clamp(a, -100, 100)",
      "pi" => "a pi = a * 3.14159...",
      _ => op.Name
    };
  }
}
