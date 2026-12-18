using GPSR.Utils.Configuration;

namespace GPSR.Data.Configuration {

  public enum DataSourceType {
    DataSet,
    DataBuffer, // planned
    DataStream  // planned
  }

  public abstract class DataSourceConfiguration : ConfigurationBase {
    public abstract DataSourceType Type { get; } // "type" in configuration files

    public string? Id { get; set; }
    public string? ParentId { get; set; }
  }
}
