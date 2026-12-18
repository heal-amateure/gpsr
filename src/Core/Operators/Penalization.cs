using GPSR.Core.Algorithms;
using System;
using System.Collections.Generic;
using System.Text;

namespace GPSR.Core.Operators {
  public class Penalization {

    public double PenalizeOversize(Algorithm pgp, RPN<Symbol> o) {
      o.PearsonR = o.Count > pgp.Configuration.SymbolCount ? o.PearsonR * (pgp.Configuration.SymbolCount / (double)o.Count) : o.PearsonR;
      return o.PearsonR;

      o.NMSE = o.Count > pgp.Configuration.SymbolCount ? o.NMSE * ((double)o.Count / pgp.Configuration.SymbolCount) : o.NMSE;
      return o.NMSE;
    }
  }
}
