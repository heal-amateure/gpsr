using GPSR.Data.Configuration;
using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {

  // A complete experiment: the content of one configuration file.
  public class GpsrConfiguration : ConfigurationBase {
    public AlgorithmConfiguration Algorithm { get; set; } = new NSGAIIAlgorithmConfiguration();
    public TaskConfiguration Task { get; set; } = new();
    public DataSourceConfiguration DataSource { get; set; } = new DataSetConfiguration();

    public override void Validate() {
      Algorithm.Validate();
      Task.Validate();
      DataSource.Validate();
    }
  }
}
