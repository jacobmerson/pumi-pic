//
// Created by Fuad Hasan on 2/26/25.
//

#ifndef PUMIPIC_PARTICLETRACER_H
#define PUMIPIC_PARTICLETRACER_H

#include <pumipic_adjacency.tpp>
#include <optional>
#include "pumipic_ptcl_ops.hpp"

namespace pumipic { namespace detail {
template<class Field>
struct ResetSearchCompletion {
    Field done;
    OMEGA_H_DEVICE void operator()(int,int pid,bool mask) const {
        if(mask)done(pid)=0;
    }
};
}}

template<typename ParticleType, typename Func>
class ParticleTracer {
public:
    ParticleTracer(pumipic::Mesh &picparts, pumipic::ParticleStructure<ParticleType> *ptcls, Func &func,
                   std::optional<double> tolerance = std::nullopt) :
            picparts_(picparts),  ptcls_(ptcls), func_(func), func_set_(true) {

        oh_mesh_ = *picparts_.mesh();
        elmAreas_ = Omega_h::measure_elements_real(&oh_mesh_);
        search_maps_ = pumipic::compute_search_maps(oh_mesh_);

        if (tolerance.has_value()) {
            tolerance_ = tolerance.value();
        } else {
            tolerance_ = pumipic::compute_tolerance_from_area(elmAreas_);
        }
    }

    void rebuild(bool migrate) {
       updatePtclPositions();
       if(migrate) {
          pumipic::migrate_lb_ptcls(picparts_, ptcls_, elem_ids_, 1.05);
          refresh_workspace();
          // Element numbers after migration are local to the receiving mesh.
          auto elements=elem_ids_,next=next_elem_ids_;
          auto reset_parent=PS_LAMBDA(int e,int pid,bool mask){if(mask)elements(pid)=next(pid)=e;};
          pumipic::parallel_for(ptcls_,reset_parent,"tracer_migrated_parents");
       }
    }

    // Reuse mesh geometry and workspace without updating particle coordinates
    // or rebuilding/migrating the particle structure.
    bool trace(int looplimit = 0, bool debug = false) {
        if(workspace_initialized_)refresh_workspace();
        if (!validate_internal_data_sizes()) {
            return false;
        }
        reset_particle_done();

        // check if the function is set
        if (!func_set_) {
            printf("[ERROR] ParticleTracer: Function is not set. Use overload of search(func) or construct with functor\n");
            return false;
        }

        auto particle_orig = ptcls_->template get<0>();
        auto particle_dest = ptcls_->template get<1>();
        auto particle_ids = ptcls_->template get<2>();

        bool success = pumipic::trace_particle_through_mesh(oh_mesh_, ptcls_, particle_orig, particle_dest,
                                                            particle_ids, elem_ids_, next_elem_ids_,
                                                            true, inter_faces_, inter_points_, last_exits_, looplimit, debug,
                                                            func_, elmAreas_, ptcl_done_,
                                                            tolerance_, search_maps_);

        if (!success) {
            printf("[ERROR] ParticleTracer: Failed to trace particles through the mesh.\n");
            return false;
        }

        workspace_initialized_=true;
        return true;
    }

    bool search(bool migrate = true) {
        if (!trace(0, true)) return false;
        rebuild(migrate);
        return true;
    }

    [[nodiscard]]
    pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>> getElementIds() const { return pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>>(elem_ids_); }

    [[nodiscard]]
    pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>> getIntersectionFaces() const { return pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>>(inter_faces_); }

    [[nodiscard]]
    pumipic::ReadOnlySearchField<pumipic::SearchPoint<ParticleType>> getIntersectionPoints() const { return pumipic::ReadOnlySearchField<pumipic::SearchPoint<ParticleType>>(inter_points_); }

    [[nodiscard]]
    pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>> GetLastExits() const { return pumipic::ReadOnlySearchField<pumipic::SearchInteger<ParticleType>>(last_exits_); }

    void updatePtclPositions() {
        auto origin = ptcls_->template get<0>();
        auto dest = ptcls_->template get<1>();
        auto updatePtclPos = PS_LAMBDA(const int &, const int &pid, const bool &mask) {
            if(!mask)return;
            origin(pid, 0) = dest(pid, 0);
            origin(pid, 1) = dest(pid, 1);
            origin(pid, 2) = dest(pid, 2);

            dest(pid, 0) = 0.0;
            dest(pid, 1) = 0.0;
            dest(pid, 2) = 0.0;
        };
        ps::parallel_for(ptcls_, updatePtclPos, "updatePtclPositions");
    }

private:
    bool func_set_ = false;
    bool workspace_initialized_ = false;
    double tolerance_ = 1e-10;

    Omega_h::Mesh oh_mesh_;
    pumipic::Mesh &picparts_;
    pumipic::ParticleStructure<ParticleType> *ptcls_;
    Func &func_;

    pumipic::SearchInteger<ParticleType> elem_ids_;
    pumipic::SearchInteger<ParticleType> next_elem_ids_;
    pumipic::SearchInteger<ParticleType> inter_faces_;
    pumipic::SearchPoint<ParticleType> inter_points_;
    pumipic::SearchInteger<ParticleType> last_exits_;
    Omega_h::Reals elmAreas_;
    Omega_h::Reals search_maps_;
    pumipic::SearchInteger<ParticleType> ptcl_done_;


    bool validate_internal_data_sizes() {
        int dim = oh_mesh_.dim();

        if (int(elem_ids_.size()) != int(next_elem_ids_.size()) || int(elem_ids_.size()) != int(inter_faces_.size()) ||
            int(elem_ids_.size()) != int(inter_points_.size()) || int(elem_ids_.size()) != int(last_exits_.size()) ||
            int(elem_ids_.size()) != int(ptcl_done_.size())) {
            printf("[ERROR] ParticleTracer: internal data arrays are not of the appropriate size.\nSize of elem_ids: %d, "
                   "next_elem_ids: %d, inter_faces: %d, inter_points: %d last_exits: %d ptcl_done: %d\n",
                   int(elem_ids_.size()), int(next_elem_ids_.size()), int(inter_faces_.size()), int(inter_points_.size()),
                   int(last_exits_.size()),
                   int(ptcl_done_.size()));
            return false;
        }

        // has to be either 0 or equal to the capacity of the particle structure
        if ((int(elem_ids_.size()) != 0) && (int(elem_ids_.size()) != ptcls_->capacity())) {
            printf("[ERROR] ParticleTracer: internal data arrays are not of appropriate size.\nSize of elem_ids has to"
                   " be equal to the capacity of the particle structure.\nSize of elem_ids: %d, capacity: %d\n",
                   int(elem_ids_.size()), ptcls_->capacity());
            return false;
        }

        return true;
    }

    void refresh_workspace() {
        const pumipic::SearchStorage<ParticleType> state(ptcls_);
        elem_ids_=state.element;next_elem_ids_=state.next;
        inter_faces_=state.face;inter_points_=state.point;
        last_exits_=state.last_exit;ptcl_done_=state.done;
    }

    void reset_particle_done() {
        if(!ptcl_done_.isAllocated())return;
        auto reset=pumipic::detail::ResetSearchCompletion<pumipic::SearchInteger<ParticleType>>{ptcl_done_};
        pumipic::parallel_for(ptcls_,reset,"tracer_reset_completion");
    }

};

#endif //PUMIPIC_PARTICLETRACER_H
