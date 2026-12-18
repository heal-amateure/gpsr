namespace GPSR.Utils.Configuration {
  public interface IConfiguration {
    // Where the configuration was loaded from (absolute URI), null if it was created in code.
    string? Url { get; set; }

    event EventHandler<EventArgs<IConfiguration>>? Updated;
    void Update(IConfiguration newConfiguration); // performs changes and raises Updated event
    void Validate(); // throws a ConfigurationException if the settings are unusable
  }
}
