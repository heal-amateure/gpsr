using GPSR.Core;

namespace GPSR.Llm {

  // Representation statistics of a population snapshot. Used to tell the LLM which operators,
  // variables and sub-formulas are already over-represented (and therefore should not be mutated
  // in), and optionally to reject proposals that increase over-representation.
  public sealed class PopulationProfile {
    public IReadOnlyDictionary<string, double> OperatorShare { get; }   // share of all operator occurrences
    public IReadOnlyDictionary<string, double> VariableShare { get; }   // share of all variable occurrences
    public IReadOnlyDictionary<string, double> PatternPrevalence { get; } // fraction of individuals containing the pattern

    public IReadOnlyList<string> OverrepresentedOperators { get; }
    public IReadOnlyList<string> UnderrepresentedOperators { get; }
    public IReadOnlyList<string> OverrepresentedVariables { get; }
    public IReadOnlyList<string> OverrepresentedPatterns { get; }   // most prevalent first

    public int MaxPatternSize { get; }
    public double PatternThreshold { get; }

    // factor:           an operator/variable is over-represented if its share exceeds factor * uniform share,
    //                   under-represented if it is below uniform share / factor.
    // patternThreshold: a sub-formula is over-represented if at least this fraction of individuals contains it.
    public PopulationProfile(IReadOnlyList<RPN<Symbol>> population, RpnGrammar grammar,
                             double factor = 2.0, double patternThreshold = 0.3, int maxPatternSize = 7, int maxReportedPatterns = 10) {
      MaxPatternSize = maxPatternSize;
      PatternThreshold = patternThreshold;

      var opCounts = grammar.Operators.ToDictionary(o => o.Symbol, _ => 0);
      var varCounts = grammar.Variables.ToDictionary(v => v, _ => 0);
      var patternCounts = new Dictionary<string, int>(StringComparer.Ordinal);

      foreach (var p in population) {
        foreach (var s in p) {
          if (s.Type == SymbolType.Operator && opCounts.ContainsKey(s.Opr.Symbol)) opCounts[s.Opr.Symbol]++;
          else if (s.Type == SymbolType.Variable && varCounts.ContainsKey(s.Var.Name)) varCounts[s.Var.Name]++;
        }
        foreach (var pattern in RpnGrammar.Patterns(p, maxPatternSize)) {
          patternCounts[pattern] = patternCounts.GetValueOrDefault(pattern) + 1;
        }
      }

      OperatorShare = Shares(opCounts);
      VariableShare = Shares(varCounts);
      int n = Math.Max(1, population.Count);
      PatternPrevalence = patternCounts.ToDictionary(kv => kv.Key, kv => (double)kv.Value / n, StringComparer.Ordinal);

      double uniformOp = opCounts.Count > 0 ? 1.0 / opCounts.Count : 0;
      double uniformVar = varCounts.Count > 0 ? 1.0 / varCounts.Count : 0;
      OverrepresentedOperators = OperatorShare.Where(kv => kv.Value > factor * uniformOp).OrderByDescending(kv => kv.Value).Select(kv => kv.Key).ToList();
      UnderrepresentedOperators = OperatorShare.Where(kv => kv.Value < uniformOp / factor).OrderBy(kv => kv.Value).Select(kv => kv.Key).ToList();
      // With a single variable "over-representation" is meaningless.
      OverrepresentedVariables = varCounts.Count < 2 ? [] :
        VariableShare.Where(kv => kv.Value > factor * uniformVar).OrderByDescending(kv => kv.Value).Select(kv => kv.Key).ToList();
      OverrepresentedPatterns = PatternPrevalence.Where(kv => kv.Value >= patternThreshold)
        .OrderByDescending(kv => kv.Value).ThenBy(kv => kv.Key, StringComparer.Ordinal)
        .Take(maxReportedPatterns).Select(kv => kv.Key).ToList();
    }

    public double PrevalenceOf(IEnumerable<Symbol> subformula) {
      // The pattern of the whole sub-formula is the one with the most symbols.
      var whole = RpnGrammar.Patterns(subformula, int.MaxValue).OrderByDescending(p => p.Length).FirstOrDefault();
      return whole != null ? PatternPrevalence.GetValueOrDefault(whole) : 0.0;
    }

    // True if the child adds over-represented material compared to its parent:
    // more occurrences of an over-represented operator/variable, or an over-represented
    // sub-formula the parent did not contain.
    public bool IncreasesOverrepresentation(IReadOnlyList<Symbol> parent, IReadOnlyList<Symbol> child, out string reason) {
      foreach (var op in OverrepresentedOperators) {
        if (CountOperator(child, op) > CountOperator(parent, op)) { reason = $"adds over-represented operator '{op}'"; return true; }
      }
      foreach (var v in OverrepresentedVariables) {
        if (CountVariable(child, v) > CountVariable(parent, v)) { reason = $"adds over-represented variable '{v}'"; return true; }
      }
      if (OverrepresentedPatterns.Count > 0) {
        var parentPatterns = RpnGrammar.Patterns(parent, MaxPatternSize);
        var childPatterns = RpnGrammar.Patterns(child, MaxPatternSize);
        foreach (var pattern in OverrepresentedPatterns) {
          if (childPatterns.Contains(pattern) && !parentPatterns.Contains(pattern)) { reason = $"adds over-represented sub-formula '{pattern}'"; return true; }
        }
      }
      reason = "";
      return false;
    }

    private static int CountOperator(IEnumerable<Symbol> p, string op) => p.Count(s => s.Type == SymbolType.Operator && s.Opr.Symbol == op);
    private static int CountVariable(IEnumerable<Symbol> p, string v) => p.Count(s => s.Type == SymbolType.Variable && s.Var.Name == v);

    private static Dictionary<string, double> Shares(Dictionary<string, int> counts) {
      double total = Math.Max(1, counts.Values.Sum());
      return counts.ToDictionary(kv => kv.Key, kv => kv.Value / total, StringComparer.Ordinal);
    }
  }
}
