namespace GPSR.Data.Configuration {
  public class DataSetConfiguration : DataSourceConfiguration {
    public override DataSourceType Type => DataSourceType.DataSet;

    public string? Name { get; set; }
    public string? Description { get; set; }
    public string? Version { get; set; }

    // csv file (separator ';', decimal point '.'). A relative path refers to the directory of the
    // configuration file, or to the working directory if the configuration was created in code.
    public string? FilePath { get; set; }

    public string ResolveFilePath() {
      Validate();
      if (!Path.IsPathRooted(FilePath) && Uri.TryCreate(Url, UriKind.Absolute, out var url) && url.IsFile)
        return Path.GetFullPath(Path.Combine(Path.GetDirectoryName(url.LocalPath)!, FilePath!));
      return Path.GetFullPath(FilePath!);
    }

    public override void Validate() => Require(!string.IsNullOrWhiteSpace(FilePath), "dataSource.filePath is missing.");
  }
}
