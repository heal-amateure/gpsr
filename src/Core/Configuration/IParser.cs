using GPSR.Utils.Configuration;

namespace GPSR.Core.Configuration {
  // Reads configurations. T is GpsrConfiguration for a complete file or the type of a single part
  // (AlgorithmConfiguration, TaskConfiguration, DataSourceConfiguration). A part is taken from its
  // section (algorithm, task, dataSource) or, if the file has no sections, from the whole file.
  // Without T, a GpsrConfiguration is returned.
  public interface IParser {
    IConfiguration Parse(Uri uri);

    T Parse<T>(Uri uri) where T : IConfiguration;

    IConfiguration Parse(string text);

    T Parse<T>(string text) where T : IConfiguration;
  }
}
