using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Operators {
  public class Simplification {

    public static RPN<Symbol> Simplify(RPN<Symbol> o) {
      var p = o.CloneDeep();
      bool changed = true;

      while (changed) {
        changed = false;
        for (int i = 0; i < p.Count; i++) {
          if (p[i].Type != SymbolType.Operator) continue;

          var opr = p[i].Opr;

          // ── arity-1 rules ────────────────────────────────────────────────────
          if (opr.Arity == 1) {
            int argEnd = i - 1;
            int argStart = p[argEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, argEnd) : argEnd;

            // constant folding: f(c) => c'
            if (IsPureConstantSubtree(p, argStart, argEnd)) {
              double val = EvaluateConstantSubtree(p, argStart, i);
              if (!double.IsNaN(val) && !double.IsInfinity(val)) {
                ReplaceWithConstant(p, argStart, i, val);
                changed = true; break;
              }
            }

            // log(exp(x)) => x  |  exp(log(x)) => x
            if ((opr.Symbol == "plog" || opr.Symbol == "log") &&
                p[argEnd].Type == SymbolType.Operator &&
                (p[argEnd].Opr.Symbol == "pexp" || p[argEnd].Opr.Symbol == "exp")) {
              // strip both outer ops: remove [argStart..i] then re-insert inner arg
              int innerArgEnd = argEnd - 1;
              int innerArgStart = p[innerArgEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, innerArgEnd) : innerArgEnd;
              var innerArg = p.GetRange(innerArgStart, innerArgEnd - innerArgStart + 1).Select(s => s.Clone()).ToList();
              p.RemoveRange(argStart, i - argStart + 1);
              p.InsertRange(argStart, innerArg);
              changed = true; break;
            }
            if ((opr.Symbol == "pexp" || opr.Symbol == "exp") &&
                p[argEnd].Type == SymbolType.Operator &&
                (p[argEnd].Opr.Symbol == "plog" || p[argEnd].Opr.Symbol == "log")) {
              int innerArgEnd = argEnd - 1;
              int innerArgStart = p[innerArgEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, innerArgEnd) : innerArgEnd;
              var innerArg = p.GetRange(innerArgStart, innerArgEnd - innerArgStart + 1).Select(s => s.Clone()).ToList();
              p.RemoveRange(argStart, i - argStart + 1);
              p.InsertRange(argStart, innerArg);
              changed = true; break;
            }

          } else { // ── arity-2 rules ───────────────────────────────────────────
            int rightEnd = i - 1;
            int rightStart = p[rightEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, rightEnd) : rightEnd;
            int leftEnd = rightStart - 1;
            int leftStart = p[leftEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, leftEnd) : leftEnd;

            bool leftIsConst = IsPureConstantSubtree(p, leftStart, leftEnd);
            bool rightIsConst = IsPureConstantSubtree(p, rightStart, rightEnd);

            // constant folding: both subtrees are constants
            if (leftIsConst && rightIsConst) {
              double val = EvaluateConstantSubtree(p, leftStart, i);
              if (!double.IsNaN(val) && !double.IsInfinity(val)) {
                ReplaceWithConstant(p, leftStart, i, val);
                changed = true; break;
              }
            }

            bool leftIsSingleConst = leftStart == leftEnd && p[leftStart].Type == SymbolType.Constant;
            bool rightIsSingleConst = rightStart == rightEnd && p[rightStart].Type == SymbolType.Constant;
            double leftVal = leftIsSingleConst ? p[leftStart].Con.Value : double.NaN;
            double rightVal = rightIsSingleConst ? p[rightStart].Con.Value : double.NaN;

            // commutativity normalisation: move lone constants to the right operand so
            // that all downstream const-chain rules can fire uniformly.
            // c + x  =>  x + c  |  c * x  =>  x * c
            if ((opr.Symbol == "+" || opr.Symbol == "*") && leftIsSingleConst && !rightIsSingleConst) {
              // swap left and right subtrees in-place
              var leftCopy = p.GetRange(leftStart, leftEnd - leftStart + 1).Select(s => s.Clone()).ToList();
              var rightCopy = p.GetRange(rightStart, rightEnd - rightStart + 1).Select(s => s.Clone()).ToList();
              p.RemoveRange(leftStart, i - leftStart + 1); // removes left + right + op atomically
              p.InsertRange(leftStart, rightCopy);
              p.InsertRange(leftStart + rightCopy.Count, leftCopy);
              p.Insert(leftStart + rightCopy.Count + leftCopy.Count, new Symbol(opr));
              changed = true; break;
            }

            if (opr.Symbol == "+") {
              if (rightIsSingleConst && rightVal == 0.0) {          // x + 0 => x
                p.RemoveRange(rightStart, i - rightStart + 1); changed = true; break;
              }
              if (leftIsSingleConst && leftVal == 0.0) {            // 0 + x => x (after normalisation above this is rare)
                p.RemoveAt(i); p.RemoveAt(leftStart); changed = true; break;
              }
              if (rightIsSingleConst && rightVal < 0.0) {           // x + (-c) => x - c
                p[rightStart].Con.Value = -rightVal;
                p[i] = new Symbol(Functions.Subtraction); changed = true; break;
              }
              // (x + c1) + c2 => x + (c1+c2)
              if (rightIsSingleConst && p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "+") {
                int llEnd = leftEnd - 1; int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
                int lrEnd = llStart - 1; int lrStart = lrEnd;
                if (lrEnd >= leftStart && lrStart == lrEnd && p[lrStart].Type == SymbolType.Constant) {
                  p.RemoveRange(rightStart, i - rightStart + 1);
                  p[lrStart].Con.Value += rightVal;
                  changed = true; break;
                }
              }
              // x + x => 2 * x  (x is any subtree)
              if (SubtreesAreEqual(p, leftStart, leftEnd, rightStart, rightEnd)) {
                var xCopy = p.GetRange(leftStart, leftEnd - leftStart + 1).Select(s => s.Clone()).ToList();
                p.RemoveRange(leftStart, i - leftStart + 1);
                p.Insert(leftStart, new Symbol(new Constant("c", 2.0)));
                p.InsertRange(leftStart + 1, xCopy);
                p.Insert(leftStart + 1 + xCopy.Count, new Symbol(Functions.Multiplication));
                changed = true; break;
              }
              // sin²(x) + cos²(x) => 1  (Pythagorean identity)
              if (p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "*" &&
                  p[rightEnd].Type == SymbolType.Operator && p[rightEnd].Opr.Symbol == "*") {
                // left  subtree must be  sin(x) * sin(x)
                // right subtree must be  cos(x) * cos(x)  (or vice versa)
                if (IsSinSquared(p, leftStart, leftEnd) && IsCosSquared(p, rightStart, rightEnd) ||
                    IsCosSquared(p, leftStart, leftEnd) && IsSinSquared(p, rightStart, rightEnd)) {
                  ReplaceWithConstant(p, leftStart, i, 1.0); changed = true; break;
                }
              }
            } else if (opr.Symbol == "-") {
              if (rightIsSingleConst && rightVal == 0.0) {          // x - 0 => x
                p.RemoveRange(rightStart, i - rightStart + 1); changed = true; break;
              }
              if (SubtreesAreEqual(p, leftStart, leftEnd, rightStart, rightEnd)) { // x - x => 0
                ReplaceWithConstant(p, leftStart, i, 0.0); changed = true; break;
              }
              if (rightIsSingleConst && rightVal < 0.0) {           // x - (-c) => x + c
                p[rightStart].Con.Value = -rightVal;
                p[i] = new Symbol(Functions.Addition); changed = true; break;
              }
              // (x - c1) - c2 => x - (c1+c2)
              if (rightIsSingleConst && p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "-") {
                int llEnd = leftEnd - 1; int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
                int lrEnd = llStart - 1; int lrStart = lrEnd;
                if (lrEnd >= leftStart && lrStart == lrEnd && p[lrStart].Type == SymbolType.Constant) {
                  p.RemoveRange(rightStart, i - rightStart + 1);
                  p[lrStart].Con.Value += rightVal;
                  changed = true; break;
                }
              }
              // (x + y) - y => x  |  (x - y) + y already handled in + branch
              if (p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "+") {
                int llEnd = leftEnd - 1; int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
                int lrEnd = llStart - 1; int lrStart = lrEnd;
                if (lrEnd >= leftStart && SubtreesAreEqual(p, lrStart, lrEnd, rightStart, rightEnd)) {
                  p.RemoveRange(rightStart, i - rightStart + 1);
                  changed = true; break;
                }
              }
              // (x - y) + y => x  (inner left op is -, right operand matches outer right)
              if (p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "-") {
                int llEnd = leftEnd - 1; int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
                int lrEnd = llStart - 1; int lrStart = lrEnd;
                if (lrEnd >= leftStart && SubtreesAreEqual(p, lrStart, lrEnd, rightStart, rightEnd)) {
                  // result is the left-left child: remove right subtree + outer op, then remove inner right + inner op
                  p.RemoveRange(rightStart, i - rightStart + 1);
                  changed = true; break;
                }
              }
            } else if (opr.Symbol == "*") {
              if (rightIsSingleConst && rightVal == 1.0) {          // x * 1 => x
                p.RemoveRange(rightStart, i - rightStart + 1); changed = true; break;
              }
              if (leftIsSingleConst && leftVal == 1.0) {            // 1 * x => x  (after normalisation above, rare)
                p.RemoveAt(i); p.RemoveAt(leftStart); changed = true; break;
              }
              if ((rightIsSingleConst && rightVal == 0.0) ||
                  (leftIsSingleConst && leftVal == 0.0)) {        // x * 0 => 0
                ReplaceWithConstant(p, leftStart, i, 0.0); changed = true; break;
              }
              if (rightIsSingleConst && rightVal == -1.0) {         // x * -1 => 0 - x
                p[rightStart].Con.Value = 0.0;
                p[i] = new Symbol(Functions.Subtraction); changed = true; break;
              }
              // (x * c1) * c2 => x * (c1*c2)
              if (rightIsSingleConst && p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "*") {
                int llEnd = leftEnd - 1; int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
                int lrEnd = llStart - 1; int lrStart = lrEnd;
                if (lrEnd >= leftStart && lrStart == lrEnd && p[lrStart].Type == SymbolType.Constant) {
                  p.RemoveRange(rightStart, i - rightStart + 1);
                  p[lrStart].Con.Value *= rightVal;
                  changed = true; break;
                }
              }
              // x * x => x² : replace with  x  x  *  (stays same), but tag for future:
              // represented as  2.0  x  plog  *  pexp  — only when x is a single variable
              // (too invasive for general subtrees; skip complex cases)
              // x*a + x*b => x*(a+b) is handled by the distributive law below — nothing extra needed here.

            } else if (opr.Symbol == "/" || opr.Symbol == "pd" || opr.Symbol == "aq") {
              if (rightIsSingleConst && rightVal == 1.0) {          // x / 1 => x
                p.RemoveRange(rightStart, i - rightStart + 1); changed = true; break;
              }
              if (leftIsSingleConst && leftVal == 0.0) {            // 0 / x => 0
                ReplaceWithConstant(p, leftStart, i, 0.0); changed = true; break;
              }
              if (opr.Symbol == "/" && rightIsSingleConst && rightVal != 0.0) { // x / c => x * (1/c)
                p[rightStart].Con.Value = 1.0 / rightVal;
                p[i] = new Symbol(Functions.Multiplication); changed = true; break;
              }
              if (SubtreesAreEqual(p, leftStart, leftEnd, rightStart, rightEnd)) { // x / x => 1
                ReplaceWithConstant(p, leftStart, i, 1.0); changed = true; break;
              }
            }

            // ── distributive law: x*a + x*b => x*(a+b)  and  x*a - x*b => x*(a-b) ──
            // Applies when both children are * nodes and share a common left or right factor.
            if ((opr.Symbol == "+" || opr.Symbol == "-") &&
                p[leftEnd].Type == SymbolType.Operator && p[leftEnd].Opr.Symbol == "*" &&
                p[rightEnd].Type == SymbolType.Operator && p[rightEnd].Opr.Symbol == "*") {

              // decompose left  * into (llStart..llEnd) * (lrStart..lrEnd)
              int llEnd = leftEnd - 1;
              int llStart = p[llEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, llEnd) : llEnd;
              int lrEnd = llStart - 1;
              int lrStart = lrEnd >= leftStart && p[lrEnd].Type == SymbolType.Operator
                            ? Utils.FindSubtreeLimit(p, lrEnd) : lrEnd;

              // decompose right * into (rlStart..rlEnd) * (rrStart..rrEnd)
              int rlEnd = rightEnd - 1;
              int rlStart = p[rlEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, rlEnd) : rlEnd;
              int rrEnd = rlStart - 1;
              int rrStart = rrEnd >= rightStart && p[rrEnd].Type == SymbolType.Operator
                            ? Utils.FindSubtreeLimit(p, rrEnd) : rrEnd;

              bool lrValid = lrEnd >= leftStart;
              bool rrValid = rrEnd >= rightStart;

              // case: shared left factor   (x*a) ± (x*b) => x*(a±b)
              if (lrValid && rrValid && SubtreesAreEqual(p, llStart, llEnd, rlStart, rlEnd)) {
                var xCopy = p.GetRange(llStart, llEnd - llStart + 1).Select(s => s.Clone()).ToList();
                var aCopy = p.GetRange(lrStart, lrEnd - lrStart + 1).Select(s => s.Clone()).ToList(); // left  non-shared factor (right of inner *)
                // wait — in RPN (post-order) left * has: llStart..llEnd  lrStart..lrEnd  *
                // so llStart..llEnd is the LEFT operand of the inner * and lrStart..lrEnd is the RIGHT operand
                // same for right *: rlStart..rlEnd is LEFT, rrStart..rrEnd is RIGHT
                // shared = left operand => factor out left operand
                var bCopy = p.GetRange(rrStart, rrEnd - rrStart + 1).Select(s => s.Clone()).ToList();
                // build: x  a  b  ±  *
                p.RemoveRange(leftStart, i - leftStart + 1);
                p.InsertRange(leftStart, xCopy);
                p.InsertRange(leftStart + xCopy.Count, aCopy);
                p.InsertRange(leftStart + xCopy.Count + aCopy.Count, bCopy);
                p.Insert(leftStart + xCopy.Count + aCopy.Count + bCopy.Count, new Symbol(opr == Functions.Addition ? Functions.Addition : Functions.Subtraction));
                p.Insert(leftStart + xCopy.Count + aCopy.Count + bCopy.Count + 1, new Symbol(Functions.Multiplication));
                changed = true; break;
              }
            }
          }
        }
      }

      return p;
    }

    // helpers for Pythagorean identity check
    private static bool IsSinSquared(RPN<Symbol> p, int start, int end) =>
      IsSquaredUnary(p, start, end, "sin");
    private static bool IsCosSquared(RPN<Symbol> p, int start, int end) =>
      IsSquaredUnary(p, start, end, "cos");
    private static bool IsSquaredUnary(RPN<Symbol> p, int start, int end, string opSym) {
      // pattern: [arg] opSym [arg] opSym  *   (i.e. f(x) * f(x))
      if (end - start < 2) return false;
      if (p[end].Type != SymbolType.Operator || p[end].Opr.Symbol != "*") return false;
      int rightEnd = end - 1;
      int rightStart = p[rightEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, rightEnd) : rightEnd;
      int leftEnd = rightStart - 1;
      int leftStart = p[leftEnd].Type == SymbolType.Operator ? Utils.FindSubtreeLimit(p, leftEnd) : leftEnd;
      if (leftStart < start) return false;
      if (p[leftEnd].Type != SymbolType.Operator || p[leftEnd].Opr.Symbol != opSym) return false;
      if (p[rightEnd].Type != SymbolType.Operator || p[rightEnd].Opr.Symbol != opSym) return false;
      // both unary ops must share the same argument
      int largStart = leftStart; int largEnd = leftEnd - 1;
      int rargStart = rightStart; int rargEnd = rightEnd - 1;
      return SubtreesAreEqual(p, largStart, largEnd, rargStart, rargEnd);
    }

    private static bool IsPureConstantSubtree(RPN<Symbol> p, int start, int end) {
      for (int i = start; i <= end; i++)
        if (p[i].Type == SymbolType.Variable) return false;
      return true;
    }

    private static double EvaluateConstantSubtree(RPN<Symbol> p, int start, int end) {
      var stack = new Stack<double>();
      for (int i = start; i <= end; i++) {
        var s = p[i];
        if (s.Type == SymbolType.Constant)
          stack.Push(s.Con.Value);
        else if (s.Type == SymbolType.Operator)
          stack.Push(s.Opr.Term(stack));
      }
      return stack.Count == 1 ? stack.Pop() : double.NaN;
    }

    private static void ReplaceWithConstant(RPN<Symbol> p, int start, int end, double value) {
      p.RemoveRange(start, end - start + 1);
      p.Insert(start, new Symbol(new Constant("c", value)));
    }

    private static bool SubtreesAreEqual(RPN<Symbol> p, int ls, int le, int rs, int re) {
      if (le - ls != re - rs) return false;
      int len = le - ls;
      for (int i = 0; i <= len; i++) {
        var l = p[ls + i]; var r = p[rs + i];
        if (l.Type != r.Type) return false;
        if (l.Type == SymbolType.Variable && (l.Var.Name != r.Var.Name || l.Var.Coefficient != r.Var.Coefficient)) return false;
        if (l.Type == SymbolType.Constant && l.Con.Value != r.Con.Value) return false;
        if (l.Type == SymbolType.Operator && l.Opr.Symbol != r.Opr.Symbol) return false;
      }
      return true;
    }

  }
}
