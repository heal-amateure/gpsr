namespace GPSR.Core.Configuration {

  // Parent selection (crowded tournament) and elitism (mu + mu) are fixed parts of NSGA-II, so
  // there is nothing to configure beyond the shared settings.
  public class NSGAIIAlgorithmConfiguration : AlgorithmConfiguration {
    public override AlgorithmType Type => AlgorithmType.NSGAII;
  }
}
