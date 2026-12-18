using GPSR.Core.Algorithms;
using GPSR.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using static System.Formats.Asn1.AsnWriter;

namespace GPSR.Core.Operators {

  public class Selection {  

    public static int RandomSelection(GA pgp, RPN<Symbol>[] population, Task task) {
      return pgp.Rng.Next(population.Length);      
    }

    public static int ProportionalSelection(GA pgp, RPN<Symbol>[] population, Task task) {
      double rnd = pgp.Rng.NextDouble() * pgp.FitScoreSum;
      double cumulative = 0.0;
      for (int i = 0; i < pgp.FitScores.Length; i++) {
        cumulative += pgp.FitScores[i];
        if (rnd < cumulative) return i;
      }
      return pgp.FitScores.Length - 1; // should not happen, but just in case of rounding errors
    }
    
    public static int TournamentSelection(GA pgp, RPN<Symbol>[] population, Task task) {     
      
      // setup tournament group
      var tournament = new int[pgp.Configuration.TournamentSize];
      for (int j = 0; j < pgp.Configuration.TournamentSize; j++) {
        tournament[j] = pgp.Rng.Next(population.Length);         
      }

      // find tournament winner
      int best = tournament[0];
      for(int i = 1; i < tournament.Length; i++) { 
        // v1
        //if(task.Score.IsBetter(population[tournament[i]].Score, population[best].Score)) {
        //  best = tournament[i];
        //}

        //v2
        if (task.OptimizationDirection == OptimizationDirection.Maximize) {
          if (population[tournament[i]].Score > population[best].Score) {
            best = tournament[i];
          }
        } else {
          if (population[tournament[i]].Score < population[best].Score) {
            best = tournament[i];
          }
        }
      }      
      return best;
    }

  }
}
