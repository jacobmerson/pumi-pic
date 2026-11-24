#include "particle_backend.hpp"
#include <pumipic_adjacency.hpp>
#include <Omega_h_build.hpp>
#include <ppAssert.h>
#include <team_policy.hpp>
#include <type_traits>
#include <cstdio>
#include <string>

namespace p=pumipic;
namespace o=Omega_h;
using Particle=p::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int,double[2][3]>>;
using PS=p::ParticleStructure<Particle>;
static_assert(p::IsParticleSegment<PS::Slice<0>>::value,"Particle getters return segments");
static_assert(!p::IsParticleSegment<o::Write<o::Real>>::value,"Arrays are not particle segments");
static_assert(!std::is_assignable<decltype(std::declval<p::ReadOnlySearchField<p::SearchInteger<Particle>>>()(0)),int>::value,
    "Tracer results must remain read-only");

template<class Backend>
void label_native_members(Backend& backend) {
  constexpr int first=p::SearchStorage<Particle>::first;
  const auto ids=backend.template native_member<2>();
  const auto elements=backend.template native_member<first>();
  const auto next=backend.template native_member<first+1>();
  const auto faces=backend.template native_member<first+2>();
  const auto exits=backend.template native_member<first+3>();
  const auto done=backend.template native_member<first+4>();
  const auto points=backend.template native_member<first+5>();
  const auto crossings=backend.template native_member<first+6>();
  const p::detail::NativeSearchStorage<Backend> state(backend);
  const auto tensor=backend.template native_member<3>();
  const auto reference_tensor=static_cast<typename Backend::structure_type*>(&backend)->template get<3>();
  static_assert(p::IsParticleSegment<std::decay_t<decltype(ids)>>::value,
      "Native getters must return segments, not arrays or raw Cabana slices");
  static_assert(std::is_trivially_copyable<std::decay_t<decltype(ids)>>::value&&
      std::is_trivially_copyable<std::decay_t<decltype(points)>>::value,
      "Native segment copies must not copy owning views or reference counters");
  auto label=PS_LAMBDA(int,int pid,bool mask){
    if(!mask)return;
    const int id=ids(pid);
    elements(pid)=id%3;next(pid)=id+100;faces(pid)=id+200;
    exits(pid)=id+300;done(pid)=id%2;
    state.entity_id(pid)=id+400;state.entity_dim(pid)=id%4;
    state.contact_id(pid)=id+500;state.contact_dim(pid)=id%3;state.incoming(pid)=id+600;
    for(int d=0;d<3;++d){
      points(pid,d)=8.0*id+d;crossings(pid,d)=-8.0*id-d;
      state.position(pid,d)=2.0*id+d;state.segment_origin(pid,d)=4.0*id+d;
      state.segment_target(pid,d)=6.0*id+d;state.anchor(pid,d)=10.0*id+d;
    }
    for(int a=0;a<2;++a)for(int b=0;b<3;++b){
      tensor(pid,a,b)=16.0*id+4*a+b;
      PS_ALWAYS_ASSERT(reference_tensor(pid,a,b)==16.0*id+4*a+b);
    }
  };
  backend.parallel_for(label,"label_all_native_search_members");
}

o::HostRead<o::GO> validate(PS* particles) {
  const p::SearchStorage<Particle> state(particles);
  const auto ids=particles->get<2>();
  const auto tensor=particles->get<3>();
  o::Write<o::GO> totals(4,0);
  auto check=PS_LAMBDA(int parent,int pid,bool mask){
    if(!mask)return;
    const int id=ids(pid);
    PS_ALWAYS_ASSERT(state.element(pid)==id%3&&parent==id%3);
    PS_ALWAYS_ASSERT(state.next(pid)==id+100);
    PS_ALWAYS_ASSERT(state.face(pid)==id+200);
    PS_ALWAYS_ASSERT(state.last_exit(pid)==id+300);
    PS_ALWAYS_ASSERT(state.done(pid)==id%2);
    PS_ALWAYS_ASSERT(state.entity_id(pid)==id+400&&state.entity_dim(pid)==id%4);
    PS_ALWAYS_ASSERT(state.contact_id(pid)==id+500&&state.contact_dim(pid)==id%3);
    PS_ALWAYS_ASSERT(state.incoming(pid)==id+600);
    for(int d=0;d<3;++d){
      PS_ALWAYS_ASSERT(state.point(pid,d)==8.0*id+d);
      PS_ALWAYS_ASSERT(state.crossing(pid,d)==-8.0*id-d);
      PS_ALWAYS_ASSERT(state.position(pid,d)==2.0*id+d);
      PS_ALWAYS_ASSERT(state.segment_origin(pid,d)==4.0*id+d);
      PS_ALWAYS_ASSERT(state.segment_target(pid,d)==6.0*id+d);
      PS_ALWAYS_ASSERT(state.anchor(pid,d)==10.0*id+d);
    }
    for(int a=0;a<2;++a)for(int b=0;b<3;++b)
      PS_ALWAYS_ASSERT(tensor(pid,a,b)==16.0*id+4*a+b);
    Kokkos::atomic_add(&totals[0],o::GO(1));
    Kokkos::atomic_add(&totals[1],o::GO(id));
    Kokkos::atomic_add(&totals[2],o::GO(id)*id);
    if(id%2==0)Kokkos::atomic_add(&totals[3],o::GO(1));
  };
  p::parallel_for(particles,check,"verify_member_state_after_relocation");
  PS_ALWAYS_ASSERT(p::parallel_count_if(particles,OMEGA_H_LAMBDA(int){return true;},"count_active_storage_particles")==particles->nPtcls());
  const int unfinished=p::parallel_count_if(particles,OMEGA_H_LAMBDA(int pid){return !state.done(pid);},"count_member_predicate");
  const o::HostRead<o::GO> host(totals);
  PS_ALWAYS_ASSERT(unfinished==host[3]);
  return host;
}

int main(int argc,char** argv) {
  o::Library library(&argc,&argv);
  if(argc!=3&&argc!=4)return 2;
  const int dim=std::stoi(argv[1]);const std::string backend=argv[2];
  if((dim!=2&&dim!=3)||!p::testing::valid_backend(backend))return 2;
  const int rank=library.world()->rank(),ranks=library.world()->size();
  auto mesh=o::build_box(library.self(),OMEGA_H_SIMPLEX,1,1,dim==3?1:0,2,2,dim==3?2:0);
  const int ne=mesh.nelems();
  PS::kkLidView ppe("ppe",ne);PS::kkGidView gids("gids",ne);
  o::parallel_for(ne,OMEGA_H_LAMBDA(int e){ppe(e)=1+e%5;gids(e)=e;});
  int count=0;for(int e=0;e<ne;++e)count+=1+e%5;
  auto policy=p::TeamPolicyAuto(ne,32);
  auto particles=p::testing::make_particles<Particle>(backend,policy,ne,count,ppe,gids);
  const auto vertices=mesh.ask_elem_verts();const auto coordinates=mesh.coords();
  auto origin=particles->get<0>(),target=particles->get<1>();const auto ids=particles->get<2>();
  o::Write<int> sequence(1,0);
  auto initialize=PS_LAMBDA(int e,int pid,bool mask){
    if(!mask)return;
    ids(pid)=rank*count+Kokkos::atomic_fetch_add(&sequence[0],1);
    for(int d=0;d<3;++d){
      double center=0;
      if(d<dim)for(int v=0;v<=dim;++v)center+=coordinates[dim*vertices[(dim+1)*e+v]+d]/(dim+1);
      origin(pid,d)=center;
      target(pid,d)=d<dim?0.9*center+0.1*coordinates[dim*vertices[(dim+1)*e]+d]:0;
    }
  };
  p::parallel_for(particles.get(),initialize,"member_storage_initial_paths");
  p::SearchInteger<Particle> elements,faces;
  p::SearchPoint<Particle> points;
  PS_ALWAYS_ASSERT(p::search_mesh(mesh,particles.get(),origin,target,ids,elements,true,faces,points,100,0));
  auto contained=PS_LAMBDA(int e,int pid,bool mask){if(mask)PS_ALWAYS_ASSERT(elements(pid)==e&&faces(pid)==-1);};
  p::parallel_for(particles.get(),contained,"verify_contained_member_search");

  if(argc==4){
    const std::string failure=argv[3];
    if(failure=="external-origin"||failure=="external-destination"){
      // Intentionally invalid input: wrapping an external allocation in a
      // Segment must not bypass the particle-structure ownership check.
      typename decltype(origin)::ViewType values("unowned_positions",particles->capacity());
      decltype(origin) external(values);
      if(failure=="external-origin")origin=external;
      else target=external;
      p::search_mesh(mesh,particles.get(),origin,target,ids,elements,true,faces,points,100,0);
    }else if(failure=="foreign-origin"||failure=="foreign-state"){
      auto foreign=p::testing::make_particles<Particle>(backend,policy,ne,count,ppe,gids);
      if(failure=="foreign-origin")origin=foreign->template get<0>();
      else elements=p::SearchStorage<Particle>(foreign.get()).element;
      p::search_mesh(mesh,particles.get(),origin,target,ids,elements,true,faces,points,100,0);
    }else return 2;
    PS_ALWAYS_ASSERT(false); // The search must reject the field before a kernel.
  }

  auto state=p::SearchStorage<Particle>(particles.get());
  p::with_backend(particles.get(),[](auto& backend){label_native_members(backend);});
  // Temporary routing buffers belong to the existing rebuild/migration
  // protocol. Authoritative search fields stay in the particle structure.
  PS::kkLidView parent("rebuild_route",particles->capacity());
  auto route=PS_LAMBDA(int,int pid,bool mask){parent(pid)=mask?state.element(pid):-1;};
  p::parallel_for(particles.get(),route,"route_member_rebuild");
  const int capacity_before=particles->capacity();
  particles->rebuild(parent);
  auto before=validate(particles.get());
  state=p::SearchStorage<Particle>(particles.get());
  PS::kkLidView moved_parent("migrate_route",particles->capacity()),process("migrate_process",particles->capacity());
  const auto moved_ids=particles->get<2>();
  auto migrate_route=PS_LAMBDA(int,int pid,bool mask){
    moved_parent(pid)=mask?state.element(pid):-1;
    process(pid)=mask?(rank+1+(moved_ids(pid)%2))%ranks:rank;
  };
  p::parallel_for(particles.get(),migrate_route,"route_member_migration");
  particles->migrate(moved_parent,process);
  auto after=validate(particles.get());
  for(int i=0;i<3;++i){
    long long local_before=before[i],local_after=after[i],global_before=0,global_after=0;
    MPI_Allreduce(&local_before,&global_before,1,MPI_LONG_LONG,MPI_SUM,library.world()->get_impl());
    MPI_Allreduce(&local_after,&global_after,1,MPI_LONG_LONG,MPI_SUM,library.world()->get_impl());
    PS_ALWAYS_ASSERT(global_before==global_after);
  }
  std::printf("MEMBER_STORAGE backend=%s dim=%d ranks=%d rank=%d count=%d capacity_before=%d capacity_after=%d passed=1\n",
      backend.c_str(),dim,ranks,rank,particles->nPtcls(),capacity_before,particles->capacity());
}
