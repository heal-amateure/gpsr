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

    // Roulette-wheel selection on the selection weights (GA.FitWeights), not on the raw scores, so it
    // works for minimized metrics (weight 1 / (1 + score)) as well as for maximized ones.
    public static int ProportionalSelection(GA pgp, RPN<Symbol>[] population, Task task) {
      return RouletteWheel(pgp.FitWeights, pgp.FitScoreSum, pgp.Rng);
    }

    // Index drawn with probability weights[i] / weightSum (weights >= 0, weightSum = their sum).
    public static int RouletteWheel(double[] weights, double weightSum, FastRandom rng) {
      if (!(weightSum > 0.0)) return rng.Next(weights.Length); // all weights 0: uniform
      double rnd = rng.NextDouble() * weightSum;
      double cumulative = 0.0;
      int last = 0;
      for (int i = 0; i < weights.Length; i++) {
        if (weights[i] <= 0.0) continue;
        cumulative += weights[i];
        last = i;
        if (rnd < cumulative) return i;
      }
      return last; // rounding errors: the last program with a positive weight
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
