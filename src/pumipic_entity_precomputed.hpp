#ifndef PUMIPIC_ENTITY_PRECOMPUTED_HPP
#define PUMIPIC_ENTITY_PRECOMPUTED_HPP

#include "pumipic_entity_native.hpp"
#include "entity_native/pumipic_entity_hierarchy.hpp"

namespace pumipic { namespace entity_native {
namespace precomputed {
using I=proof::Interval;

struct Cache {
  // Hot face record: anchor[3], unit normal[3], plane error, subtree band.
  // Cold face record: two projection gradients[6], three child bands.
  // The 8+9 values replace the former 15+1+1 values without extra storage.
  static constexpr int plane_stride=8,projection_stride=9;
  o::Reals planes,projection,edge;
  o::Few<o::Reals,3> admission;
  o::Reals face_inner;
  double coordinate_limit=0,position_error=0;
  o::Few<double,3> distance_error{};
  int failure_stage=0;
  bool valid=false;
};

struct LinearCache {
  double coefficient[3]{},error=0,magnitude=0;
};
OMEGA_H_DEVICE LinearCache bound_linear(const proof::Vector<3>& exact,
    double delta_limit,double delta_error,I gamma){
  LinearCache result;I magnitude,cache_error,input_error;
  for(int d=0;d<3;++d){
    const double value=exact[d].lo*.5+exact[d].hi*.5;
    result.coefficient[d]=value;
    magnitude=magnitude+I(Kokkos::abs(value))*I(delta_limit);
    cache_error=cache_error+proof::absolute(I(value)-exact[d])*I(delta_limit);
    input_error=input_error+proof::absolute(exact[d])*I(delta_error);
  }
  result.error=(gamma*magnitude+cache_error+input_error+I(0x1p-1070)).hi;
  result.magnitude=((I(1)+gamma)*magnitude).hi;
  return result;
}

// All interval/error propagation occurs here, once per mesh/envelope. The
// query algorithms below are fixed scalar operation graphs. These bounds
// establish their distance-admission contract; a complete traversal progress
// certificate remains separate from this geometry cache.
inline Cache prepare(o::Mesh& mesh,double coordinate_limit=0,double alpha=1e-8){
  PS_ALWAYS_ASSERT(mesh.dim()==3);
  Cache cache;
  const auto coords=mesh.coords();o::Write<double> absolute(coords.size());
  o::parallel_for(coords.size(),OMEGA_H_LAMBDA(int i){absolute[i]=Kokkos::abs(coords[i]);});
  const double mesh_limit=o::get_max(mesh.comm(),o::Reals(absolute));
  if(coordinate_limit==0)coordinate_limit=4*Kokkos::max(1.,mesh_limit);
  if(!(coordinate_limit>=mesh_limit&&coordinate_limit>0&&coordinate_limit<=0x1p100)){cache.failure_stage=1;return cache;}
  cache.coordinate_limit=coordinate_limit;
  const I u(0x1p-53),gamma8=I(8)*u/(I(1)-I(8)*u),gamma4=I(4)*u/(I(1)-I(4)*u);
  const double position_error=(I(16)*u*I(coordinate_limit)+I(0x1p-1070)).hi;
  cache.position_error=position_error;
  const double delta_limit=(I(2)*I(coordinate_limit)+I(2)*I(position_error)).hi;
  const double delta_error=(I(position_error)+u*I(delta_limit)/(I(1)-u)+I(0x1p-1070)).hi;
  proof::Vector<3> delta_magnitudes,delta_errors;
  for(int d=0;d<3;++d){delta_magnitudes[d]=I(delta_limit);delta_errors[d]=I(delta_error);}
  const double vertex_error=(proof::norm(delta_errors)+gamma8*proof::norm(delta_magnitudes)).hi;

  const auto edge_vertices=mesh.ask_verts_of(1),face_vertices=mesh.ask_verts_of(2);
  const auto face_edges=mesh.ask_down(2,1).ab2b;
  o::Write<double> edges(4*mesh.nents(1)),edge_errors(mesh.nents(1));
  o::Write<int> edge_valid(mesh.nents(1));
  o::parallel_for(mesh.nents(1),OMEGA_H_LAMBDA(int edge){
    edge_valid[edge]=0;
    const auto a=o::get_vector<3>(coords,edge_vertices[2*edge]),b=o::get_vector<3>(coords,edge_vertices[2*edge+1]);
    const auto exact=proof::difference<3>(b,a);const auto nominal=b-a;
    const auto norm2=proof::dot(exact,exact);
    if(!norm2.finite()||norm2.lo<=0)return;
    const double inverse=1/o::inner_product(nominal,nominal);
    if(!Kokkos::isfinite(inverse))return;
    I dot_magnitude,true_dot_magnitude,dot_error;
    for(int d=0;d<3;++d){
      edges[4*edge+d]=nominal[d];
      const auto coefficient_error=proof::absolute(I(nominal[d])-exact[d]);
      dot_magnitude=dot_magnitude+I(Kokkos::abs(nominal[d]))*I(delta_limit);
      true_dot_magnitude=true_dot_magnitude+proof::absolute(exact[d])*I(delta_limit);
      dot_error=dot_error+coefficient_error*I(delta_limit)+proof::absolute(exact[d])*I(delta_error);
    }
    edges[4*edge+3]=inverse;
    dot_error=dot_error+gamma8*dot_magnitude;
    const auto inverse_error=proof::absolute(I(inverse)-I(1)/norm2);
    const auto parameter_error=I(Kokkos::abs(inverse))*dot_error+inverse_error*true_dot_magnitude+
        gamma4*dot_magnitude*I(Kokkos::abs(inverse));
    proof::Vector<3> residual_error,residual_magnitude;
    for(int d=0;d<3;++d){
      const auto coefficient_error=proof::absolute(I(nominal[d])-exact[d]);
      residual_magnitude[d]=I(delta_limit)+I(Kokkos::abs(nominal[d]));
      // clamp is 1-Lipschitz; the residual uses delta-clamp(s)*u.
      residual_error[d]=I(delta_error)+coefficient_error+proof::absolute(exact[d])*parameter_error+
          gamma4*residual_magnitude[d]+I(0x1p-1070);
    }
    const auto error=proof::norm(residual_error)+gamma8*proof::norm(residual_magnitude);
    if(!error.finite())return;
    edge_errors[edge]=error.hi;edge_valid[edge]=1;
  },"entity_precompute_edge_errors");
  if(o::get_min(mesh.comm(),o::Read<int>(edge_valid))!=1){cache.failure_stage=2;return cache;}

  o::Write<double> planes(Cache::plane_stride*mesh.nents(2)),
      projection(Cache::projection_stride*mesh.nents(2)),
      face_errors(mesh.nents(2)),gradient_norms(3*mesh.nents(2));
  o::Write<int> face_valid(mesh.nents(2));
  o::parallel_for(mesh.nents(2),OMEGA_H_LAMBDA(int face){
    face_valid[face]=0;
    const auto a=o::get_vector<3>(coords,face_vertices[3*face]),b=o::get_vector<3>(coords,face_vertices[3*face+1]),c=o::get_vector<3>(coords,face_vertices[3*face+2]);
    const auto first=proof::difference<3>(b,a),second=proof::difference<3>(c,a),normal=proof::cross(first,second);
    const auto nn=proof::dot(normal,normal),length=proof::norm(normal);
    if(!nn.finite()||nn.lo<=0||!length.finite()||length.lo<=0)return;
    proof::Vector<3> unit,gs=proof::cross(second,normal),gt=proof::cross(normal,first);
    for(int d=0;d<3;++d){unit[d]=normal[d]/length;gs[d]=gs[d]/nn;gt[d]=gt[d]/nn;}
    const auto p=bound_linear(unit,delta_limit,delta_error,gamma8),s=bound_linear(gs,delta_limit,delta_error,gamma8),
        t=bound_linear(gt,delta_limit,delta_error,gamma8);
    const double error0=(I(s.error)+I(t.error)+gamma4*(I(1)+I(s.magnitude)+I(t.magnitude))).hi;
    proof::Vector<3> g0;for(int d=0;d<3;++d)g0[d]=-gs[d]-gt[d];
    const double norms[3]={proof::norm(g0).hi,proof::norm(gs).hi,proof::norm(gt).hi};
    const double errors[3]={error0,s.error,t.error};
    const int hot=Cache::plane_stride*face,cold=Cache::projection_stride*face;
    for(int d=0;d<3;++d){planes[hot+d]=a[d];planes[hot+3+d]=p.coefficient[d];projection[cold+d]=s.coefficient[d];projection[cold+3+d]=t.coefficient[d];}
    double diameter=0,edge_error=0;
    for(int local=0;local<3;++local){
      int opposite=0;
      while(opposite==o::simplex_down_template(2,1,local,0)||opposite==o::simplex_down_template(2,1,local,1))++opposite;
      gradient_norms[3*face+local]=norms[opposite];
      projection[cold+6+local]=errors[opposite];
      const int edge=face_edges[3*face+local];edge_error=Kokkos::max(edge_error,edge_errors[edge]);
      const auto ea=o::get_vector<3>(coords,edge_vertices[2*edge]),eb=o::get_vector<3>(coords,edge_vertices[2*edge+1]);
      diameter=Kokkos::max(diameter,proof::norm(proof::difference<3>(ea,eb)).hi);
    }
    // A wrong inside/outside projection branch can only occur within these
    // barycentric error bands. Moving to the triangle boundary costs at most
    // twice diameter times the sum of their negative-weight allowances.
    const auto branch_error=I(2)*I(diameter)*(I(s.error)+I(t.error)+I(error0));
    const auto error=I(Kokkos::max(p.error,edge_error))+branch_error;
    if(!error.finite()||!Kokkos::isfinite(p.error))return;
    planes[hot+6]=p.error;face_errors[face]=error.hi;face_valid[face]=1;
  },"entity_precompute_face_errors");
  if(o::get_min(mesh.comm(),o::Read<int>(face_valid))!=1){cache.failure_stage=3;return cache;}
  const std::array<double,3> error={{vertex_error,o::get_max(mesh.comm(),o::Reals(edge_errors)),o::get_max(mesh.comm(),o::Reals(face_errors))}};
  std::array<double,3> cover_error;
  for(int d=0;d<3;++d){cache.distance_error[d]=error[d];if(!Kokkos::isfinite(error[d])){cache.failure_stage=4;return cache;}cover_error[d]=(I(2)*I(error[d])).hi;}
  const auto face_seed=e::neighbor_tolerances<3>(mesh,{{alpha,alpha,alpha}}).values[2];
  o::Write<double> face_inner(mesh.nents(2));
  o::parallel_for(mesh.nents(2),OMEGA_H_LAMBDA(int face){
    // Enclose the actual four-term uncertain-direction operation graph.
    // The hierarchy's shared MAX makes this floor common to every copy of
    // the face before constructing any dependent edge/vertex cover.
    const I error(planes[Cache::plane_stride*face+6]);
    const double floor=((error+error+error+error)*I(1+0x1p-48)).hi;
    face_inner[face]=Kokkos::max(face_seed[face],floor);
  },"entity_precompute_inner_numerical_floor");
  const auto hierarchy=proof::build_hierarchy(mesh,face_inner,cover_error);
  if(!hierarchy.geometric_valid){cache.failure_stage=5;return cache;}
  for(int d=0;d<3;++d){
    const auto inner=hierarchy.inner[d],outer=hierarchy.outer[d];const double bound=error[d];
    o::Write<double> cutoff(mesh.nents(d));o::Write<int> valid(mesh.nents(d));
    o::parallel_for(cutoff.size(),OMEGA_H_LAMBDA(int entity){
      const double threshold=(I(inner[entity])+I(bound)).hi;
      cutoff[entity]=threshold;
      valid[entity]=Kokkos::isfinite(threshold)&&(I(threshold)+I(bound)).hi<=outer[entity];
    },"entity_precompute_admission_bands");
    if(o::get_min(mesh.comm(),o::Read<int>(valid))!=1){cache.failure_stage=6;return cache;}
    cache.admission[d]=cutoff;
  }
  const auto subtree=hierarchy.subtree;
  o::parallel_for(mesh.nents(2),OMEGA_H_LAMBDA(int face){
    planes[Cache::plane_stride*face+7]=(I(subtree[2][face])+I(planes[Cache::plane_stride*face+6])).hi;
    for(int local=0;local<3;++local){
      const int slot=Cache::projection_stride*face+6+local;
      projection[slot]=(I(subtree[1][face_edges[3*face+local]])*I(gradient_norms[3*face+local])+I(projection[slot])).hi;
    }
  },"entity_precompute_pruning_bands");
  cache.planes=planes;cache.projection=projection;cache.edge=edges;
  cache.face_inner=hierarchy.inner[2];cache.valid=true;return cache;
}
} // namespace precomputed

struct PrecomputedEntities {
  o::Reals coordinates,planes,projection,edge_cache;
  o::Few<o::LOs,4> cell_entities,entity_vertices,children;
  o::Few<o::GOs,4> global_ids;
  o::Few<o::Adj,3> incident;
  o::Few<o::Reals,3> admission;
  PrecomputedEntities(o::Mesh& mesh,const precomputed::Cache& cache,o::Reals={})
      :coordinates(mesh.coords()),planes(cache.planes),projection(cache.projection),
       edge_cache(cache.edge),admission(cache.admission){
    PS_ALWAYS_ASSERT(cache.valid);
    for(int d=0;d<=3;++d){
      global_ids[d]=mesh.globals(d);
      if(d<3){cell_entities[d]=mesh.ask_down(3,d).ab2b;incident[d]=mesh.ask_up(d,3);}
      if(d>0){entity_vertices[d]=mesh.ask_verts_of(d);children[d]=mesh.ask_down(d,d-1).ab2b;}
    }
  }
  OMEGA_H_DEVICE o::Vector<3> vertex(int id)const{return o::get_vector<3>(coordinates,id);}
  OMEGA_H_DEVICE e::Location prefer(e::Location a,e::Location b)const {
    if(a.dim==-2||b.dim==-2)return {-1,-2};
    if(b.dim<0)return a;
    if(a.dim<0||b.dim<a.dim||(b.dim==a.dim&&global_ids[b.dim][b.id]<global_ids[a.dim][a.id]))return b;
    return a;
  }
  OMEGA_H_DEVICE int owning_element(e::Location location)const {
    if(location.dim<0)return -1;
    if(location.dim==3)return location.id;
    const auto star=incident[location.dim];int owner=-1;
    for(int a=star.a2ab[location.id];a<star.a2ab[location.id+1];++a){
      const int cell=star.ab2b[a];
      if(owner<0||global_ids[3][cell]<global_ids[3][owner])owner=cell;
    }
    return owner;
  }
  OMEGA_H_DEVICE double edge_distance(int edge,const o::Vector<3>& point)const {
    const auto x=point-vertex(entity_vertices[1][2*edge]);o::Vector<3> u;
    for(int d=0;d<3;++d)u[d]=edge_cache[4*edge+d];
    const double projection=Kokkos::max(0.,Kokkos::min(1.,o::inner_product(u,x)*edge_cache[4*edge+3]));
    return o::norm(x-projection*u);
  }
  OMEGA_H_DEVICE double face_form(int face,int offset,const o::Vector<3>& delta)const {
    const auto& coefficients=offset==3?planes:projection;
    const int base=offset==3?precomputed::Cache::plane_stride*face+3:
        precomputed::Cache::projection_stride*face+offset-6;
    double value=0;for(int d=0;d<3;++d)value+=coefficients[base+d]*delta[d];return value;
  }
  OMEGA_H_DEVICE double subtree_plane_band(int face)const {
    return planes[precomputed::Cache::plane_stride*face+7];
  }
  OMEGA_H_DEVICE o::Vector<3> face_anchor(int face)const {
    o::Vector<3> anchor;
    for(int d=0;d<3;++d)anchor[d]=planes[precomputed::Cache::plane_stride*face+d];
    return anchor;
  }
  OMEGA_H_DEVICE double face_distance(int face,const o::Vector<3>& point)const {
    const auto delta=point-face_anchor(face);
    const double s=face_form(face,6,delta),t=face_form(face,9,delta);
    if(s>=0&&t>=0&&1-s-t>=0)return Kokkos::abs(face_form(face,3,delta));
    double distance=Kokkos::Experimental::infinity_v<double>;
    for(int local=0;local<3;++local)distance=Kokkos::min(distance,edge_distance(children[2][3*face+local],point));
    return distance;
  }
  template<int EntityDim>
  OMEGA_H_DEVICE e::Location descend(int id,const o::Vector<3>& point,bool known=true)const {
    e::Location best;
    if constexpr(EntityDim==3){
      for(int local=0;local<4;++local){
        const int face=children[3][4*id+local];
        const auto delta=point-face_anchor(face);
        if(Kokkos::abs(face_form(face,3,delta))<=subtree_plane_band(face))best=prefer(best,descend<2>(face,point,false));
      }
      return best.dim!=-1?best:(known?e::Location{id,3}:e::Location{-1,-2});
    }else if constexpr(EntityDim==2){
      const auto delta=point-face_anchor(id);
      const double s=face_form(id,6,delta),t=face_form(id,9,delta),weight[3]={1-s-t,s,t};
      for(int local=0;local<3;++local){
        int opposite=0;
        while(opposite==o::simplex_down_template(2,1,local,0)||opposite==o::simplex_down_template(2,1,local,1))++opposite;
        if(Kokkos::abs(weight[opposite])<=projection[precomputed::Cache::projection_stride*id+6+local])
          best=prefer(best,descend<1>(children[2][3*id+local],point,false));
      }
      if(best.dim!=-1)return best;
      const double distance=face_distance(id,point);
      if(distance<=admission[2][id])return {id,2};
    }else if constexpr(EntityDim==1){
      for(int v=0;v<2;++v)best=prefer(best,descend<0>(children[1][2*id+v],point,false));
      if(best.dim!=-1)return best;
      if(edge_distance(id,point)<=admission[1][id])return {id,1};
    }else{
      const auto delta=point-vertex(id);const double cutoff=admission[0][id];
      bool candidate=true;for(int d=0;d<3;++d)candidate&=Kokkos::abs(delta[d])<=cutoff;
      if(candidate&&o::norm(delta)<=cutoff)return {id,0};
    }
    return known?e::Location{-1,-2}:e::Location{};
  }
};

struct PrecomputedGeometry : e::EntityTraceGeometry<3,PrecomputedEntities> {
  using Base=e::EntityTraceGeometry<3,PrecomputedEntities>;
  static constexpr bool entity_continuation=true;
  static constexpr int plane_stride=precomputed::Cache::plane_stride;
  o::Reals face_inner;
  double coordinate_limit;
  PrecomputedGeometry(o::Mesh& mesh,const precomputed::Cache& cache)
      :Base(mesh,cache,{},false),face_inner(cache.face_inner),coordinate_limit(cache.coordinate_limit){planes=cache.planes;}
  OMEGA_H_DEVICE double flight_point_error(const o::Vector<3>& a,const o::Vector<3>& b)const {
    for(int d=0;d<3;++d)if(!(Kokkos::abs(a[d])<=coordinate_limit&&Kokkos::abs(b[d])<=coordinate_limit))return Kokkos::Experimental::infinity_v<double>;
    // Reconstruction error is already included in every cached form bound.
    return 0;
  }
  OMEGA_H_DEVICE typename Base::PlaneValue plane_value(int face,const o::Vector<3>& point,bool direction)const {
    double value=0;for(int d=0;d<3;++d)value+=planes[plane_stride*face+3+d]*(direction?point[d]:point[d]-planes[plane_stride*face+d]);
    return {value,planes[plane_stride*face+6]};
  }
  OMEGA_H_DEVICE double subtree_plane_band(int face)const {
    return planes[plane_stride*face+7];
  }
  OMEGA_H_DEVICE typename Base::PlaneValue refined_plane_value(int face,const o::Vector<3>& point)const{return plane_value(face,point,false);}
  OMEGA_H_DEVICE int plane_sign(int face,const o::Vector<3>& point,bool direction)const {
    bool zero=true;for(int d=0;d<3;++d)zero&=point[d]==0;
    if(direction&&zero)return 0;
    const auto value=plane_value(face,point,direction);
    return value.value>value.error?1:(value.value < -value.error?-1:2);
  }
  OMEGA_H_DEVICE bool ambiguous_direction_within_band(int face,const o::Vector<3>& point,const o::Vector<3>& direction,double)const {
    const auto a=plane_value(face,point,false),b=plane_value(face,direction,true);
    return (Kokkos::abs(a.value)+a.error+Kokkos::abs(b.value)+b.error)*(1+0x1p-48)<=face_inner[face];
  }
  OMEGA_H_DEVICE double piece_length(const o::Vector<3>&,const o::Vector<3>&,const o::Vector<3>& direction,double first,double last)const{return (last-first)*o::norm(direction);}

  OMEGA_H_DEVICE e::Location forward_entity(e::Location entity,
      const o::Vector<3>& point,const o::Vector<3>& direction)const {
    const auto& up=entities.incident[entity.dim];
    const auto vertices=entities.cell_entities[0];
    int witness=-1,common=0;
    for(int a=up.a2ab[entity.id];a<up.a2ab[entity.id+1];++a){
      const int cell=up.ab2b[a];int mask=15;bool rejected=false;
      for(int v=0;v<4;++v){
        const int face=this->face(cell,v);
        if(!this->facet_contains(face,entity))continue;
        const int sign=this->inward_sign(cell,v);
        const auto offset=plane_value(face,point,false);
        if(sign*offset.value < -offset.error){rejected=true;break;}
        if(sign*offset.value>offset.error)continue;
        const auto slope=plane_value(face,direction,true);
        if(sign*slope.value < -slope.error){rejected=true;break;}
        if(Kokkos::abs(slope.value)<=slope.error){
          if(!ambiguous_direction_within_band(face,point,direction,0))return {-1,-2};
          mask&=~(1<<v);
        }
      }
      if(rejected)continue;
      if(witness<0){witness=cell;common=mask;continue;}
      for(int v=0;v<4;++v)if(common&(1<<v)){
        bool found=false;
        for(int w=0;w<4;++w)if(mask&(1<<w))found|=vertices[4*witness+v]==vertices[4*cell+w];
        if(!found)common&=~(1<<v);
      }
    }
    if(witness<0||!common)return {-1,-2};
    if(common==15)return {witness,3};
    return this->entity_from_facets(witness,(~common)&15);
  }

  OMEGA_H_DEVICE e::Location entity_step(e::Location entity,
      const o::Vector<3>& origin,const o::Vector<3>& destination,double parameter,
      const o::Vector<3>& begin,double& next,int& tally_region)const {
    const auto direction=destination-origin;
    const auto support=forward_entity(entity,begin,direction);
    if(support.dim<0||support.dim==3)return {-1,-2};
    auto final=whole_entity_piece(support,begin,destination,tally_region);
    if(final.dim>=0){next=1;return final;}
    double first[3]{},slope[3]{},last[3]{};int count=0;
    if(support.dim==2){
      const auto anchor=entities.face_anchor(support.id);
      const auto delta=origin-anchor,target=destination-anchor;
      first[1]=entities.face_form(support.id,6,delta);first[2]=entities.face_form(support.id,9,delta);
      first[0]=1-first[1]-first[2];
      slope[1]=entities.face_form(support.id,6,direction);slope[2]=entities.face_form(support.id,9,direction);
      slope[0]=-slope[1]-slope[2];
      last[1]=entities.face_form(support.id,6,target);last[2]=entities.face_form(support.id,9,target);
      last[0]=1-last[1]-last[2];count=3;
    }else if(support.dim==1){
      const auto anchor=entities.vertex(entities.entity_vertices[1][2*support.id]);
      o::Vector<3> edge;
      for(int d=0;d<3;++d)edge[d]=entities.edge_cache[4*support.id+d];
      const double inverse=entities.edge_cache[4*support.id+3];
      first[1]=o::inner_product(origin-anchor,edge)*inverse;first[0]=1-first[1];
      slope[1]=o::inner_product(direction,edge)*inverse;slope[0]=-slope[1];
      last[1]=o::inner_product(destination-anchor,edge)*inverse;last[0]=1-last[1];count=2;
    }else return {-1,-2};
    next=1;
    for(int i=0;i<count;++i)if(last[i]<0&&slope[i]<0){
      const double candidate=-first[i]/slope[i];
      if(candidate>parameter&&candidate<next)next=candidate;
    }
    if(!(next>parameter&&next<1))return {-1,-2};
    const auto end=origin+next*direction;
    // Classification may descend to a vertex at the physical event point.
    // Tally attribution is evaluated only after that entity event is fixed.
    return whole_entity_piece(support,begin,end,tally_region);
  }

  // A remaining flight contained in a shared finite-entity band needs no
  // region owner to advance. Convexity of distance to the finite simplex
  // extends the endpoint admissions over the physical straight segment.
  OMEGA_H_DEVICE e::Location whole_entity_piece(e::Location entity,
      const o::Vector<3>& begin,const o::Vector<3>& end,int& tally_region)const {
    bool admitted=false;e::Location result;
    if(entity.dim==2){
      admitted=entities.face_distance(entity.id,begin)<=entities.admission[2][entity.id]&&
          entities.face_distance(entity.id,end)<=entities.admission[2][entity.id];
      if(admitted)result=entities.descend<2>(entity.id,end,true);
    }else if(entity.dim==1){
      admitted=entities.edge_distance(entity.id,begin)<=entities.admission[1][entity.id]&&
          entities.edge_distance(entity.id,end)<=entities.admission[1][entity.id];
      if(admitted)result=entities.descend<1>(entity.id,end,true);
    }else if(entity.dim==0){
      const double radius=entities.admission[0][entity.id];
      admitted=o::norm(begin-entities.vertex(entity.id))<=radius&&
          o::norm(end-entities.vertex(entity.id))<=radius;
      if(admitted)result=entity;
    }
    if(!admitted||result.dim<0)return {-1,-2};
    // Attribution is downstream of, and cannot alter, the entity decision.
    // Prefer the cell containing the nominal physical midpoint. A shared
    // path has a separate deterministic output tie, not a traversal owner.
    const auto midpoint=begin*.5+end*.5;
    const auto& up=entities.incident[entity.dim];
    double best=-Kokkos::Experimental::infinity_v<double>;
    tally_region=-1;
    for(int a=up.a2ab[entity.id];a<up.a2ab[entity.id+1];++a){
      const int cell=up.ab2b[a];double margin=Kokkos::Experimental::infinity_v<double>;
      for(int v=0;v<4;++v){
        const int facet=this->face(cell,v);
        margin=Kokkos::min(margin,this->inward_sign(cell,v)*plane_value(facet,midpoint,false).value);
      }
      if(margin>best||(margin==best&&(tally_region<0||entities.global_ids[3][cell]<entities.global_ids[3][tally_region]))){
        best=margin;tally_region=cell;
      }
    }
    return tally_region>=0?result:e::Location{-1,-2};
  }
};

}} // namespace pumipic::entity_native
#endif
