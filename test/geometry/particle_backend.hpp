#ifndef PUMIPIC_TEST_PARTICLE_BACKEND_HPP
#define PUMIPIC_TEST_PARTICLE_BACKEND_HPP

#include <particle_structs.hpp>
#include <memory>
#include <stdexcept>
#include <string>

namespace pumipic { namespace testing {

inline bool valid_backend(const std::string& name) {
  return name == "dps" || name == "csr" || name == "scs";
}

// Explicit experimental SCS settings, recorded by the runners: sigma=1024,
// V=1; C is selected by the backend from the supplied team policy.
template<class Particle, class Policy>
std::unique_ptr<ParticleStructure<Particle>> make_particles(
    const std::string& name, Policy& policy, int elements, int count,
    typename ParticleStructure<Particle>::kkLidView ppe,
    typename ParticleStructure<Particle>::kkGidView gids) {
  using PS = ParticleStructure<Particle>;
#ifdef PP_ENABLE_CAB
  if (name == "dps") return std::unique_ptr<PS>(new DPS<Particle>(policy,elements,count,ppe,gids));

#endif
  if (name == "csr") return std::unique_ptr<PS>(new CSR<Particle>(policy,elements,count,ppe,gids));
  if (name == "scs") return std::unique_ptr<PS>(new SellCSigma<Particle>(policy,1024,1,elements,count,ppe,gids));
  throw std::invalid_argument("Unknown particle backend: " + name);
}

}} // namespace pumipic::testing
#endif
