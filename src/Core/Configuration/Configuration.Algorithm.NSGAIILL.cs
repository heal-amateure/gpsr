using GPSR.Core.Algorithms;
using GPSR.Core.Operators;
using System.Text.Json.Serialization;

namespace GPSR.Core.Configuration {

  // Adds the settings of the population-level variation, see Operators/Variation.cs.
  public class NSGAIILLMAlgorithmConfiguration : NSGAIIAlgorithmConfiguration {
    public override AlgorithmType Type => AlgorithmType.NSGAIILLM;

    // Part (a), required. Needs a client and credentials, so it cannot come from a file: the
    // application has to set it after loading the configuration.
    [JsonIgnore]
    public Func<Algorithm, PopulationSnapshot, CancellationToken, System.Threading.Tasks.Task<IReadOnlyList<VariationCandidate>>>? PopulationVariator { get; set; }
    // Part (b), null = no injection.
    [JsonIgnore]
    public Func<NSGAIILLM, VariationPool, VariationCandidate?>? VariationInjector { get; set; } = Variation.InjectFromPool;

    public double VariationInjectionRate { get; set; } = 0.05;     // fraction of offspring slots filled from the pool
    public int VariationMaxAge { get; set; } = -1;                 // max generations between snapshot and injection (-1 = unlimited)
    public int PopulationVariationInterval { get; set; } = 1;      // start a new round every k generations (if none is running)
    public bool WaitForPopulationVariation { get; set; } = false;  // block the main loop until a round completes (reproducible, slow)

    public override void Validate() {
      base.Validate();
      Require(VariationInjectionRate is >= 0 and <= 1, "algorithm.variationInjectionRate must be in [0, 1].");
      Require(PopulationVariationInterval > 0, "algorithm.populationVariationInterval must be positive.");
    }
  }
}
