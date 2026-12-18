using GPSR.Core.Algorithms;
using GPSR.Core.Operators;

namespace GPSR.Core.Configuration {
  public class GAAlgorithmConfiguration : AlgorithmConfiguration {
    public override AlgorithmType Type => AlgorithmType.GA;

    public int Elites { get; set; } = 1;
    public int TournamentSize { get; set; } = 5;
    public Func<GA, RPN<Symbol>[], Task, int> Select { get; set; } = Selection.TournamentSelection;

    public override void Validate() {
      base.Validate();
      Require(Elites >= 0 && Elites < PopulationSize, "algorithm.elites must be in [0, populationSize).");
      Require(TournamentSize > 0, "algorithm.tournamentSize must be positive.");
    }
  }
}
