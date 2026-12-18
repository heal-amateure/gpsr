using System.Text.Json.Serialization;

namespace GPSR.Utils.Configuration {
  public abstract class ConfigurationBase : IConfiguration {

    [JsonIgnore]
    public string? Url { get; set; }

    public event EventHandler<EventArgs<IConfiguration>>? Updated;

    // Takes over all settings of newConfiguration (which must have the same type). Nested
    // configurations are updated in place, so objects holding a reference to them see the change;
    // collections are taken over by reference.
    public void Update(IConfiguration newConfiguration) {
      ArgumentNullException.ThrowIfNull(newConfiguration);
      if (newConfiguration.GetType() != GetType())
        throw new ArgumentException($"Cannot update a {GetType().Name} with a {newConfiguration.GetType().Name}.", nameof(newConfiguration));

      foreach (var property in GetType().GetProperties()) {
        if (property.GetMethod == null || property.SetMethod is not { IsPublic: true }) continue;

        var newValue = property.GetValue(newConfiguration);
        if (newValue is IConfiguration newChild && property.GetValue(this) is IConfiguration child && child.GetType() == newChild.GetType())
          child.Update(newChild);
        else
          property.SetValue(this, newValue);
      }
      Updated?.Invoke(this, new EventArgs<IConfiguration>(this));
    }

    public virtual void Validate() { }

    protected static void Require(bool condition, string message) {
      if (!condition) throw new ConfigurationException(message);
    }
  }
}
