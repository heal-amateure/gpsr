using GPSR.Utils;

namespace GPSR.Core.Configuration {
  public interface IConfiguration {
    public string Url { get; set; }

    event EventHandler<EventArgs<IConfiguration>> Updated;
    void Update(IConfiguration newConfiguration); // performs changes and raises Updated event
  }
}
