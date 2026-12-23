//! Owns construction identity and the coordinated storage/kernel/schedule tables.
//! Child import rewrites all scoped references together; callers never mint or
//! rebrand handles. Semantic refinement and target selection stay with the compiler.

use crate::identity::OwnerToken;
use crate::kernel::{internals, Kernel, KernelArena};
use crate::physical_target::{AddressableResourceClass, PhysicalDialect, VectorSupport};
use crate::schedule::{
    AnyScalarSlot, ClosedSchedule, ImportedBindings, ParametricSchedule, ScheduleBuilder,
    ScheduleConstruction,
};
use crate::storage::{AllocationAcquisition, GlobalBufferKind};
use crate::storage::{
    AllocationLiveness, AnyBufferView, GlobalAllocationId, GlobalAllocationTopology,
    LocalAllocationTopology, TopologyBuilder,
};
use seismic_lang::expr::{BoolExpr, DecisionId, ExprArena, NatExpr};
use seismic_lang::ids::{ParameterId, RepresentationId};

/// An unfinished structured repeat. Its constructor owns all header/result
/// destinations; finishing consumes the actual body product exactly once.
pub struct RepeatConstruction {
    body: u32,
    binding: crate::schedule::LoopBinding,
    initial: crate::region::Product<crate::region::ValueOperand>,
    header: crate::region::Product<crate::region::ValueDestination>,
    result: crate::region::Product<crate::region::ValueDestination>,
}
impl RepeatConstruction {
    pub fn body(&self) -> u32 {
        self.body
    }
    pub fn binding(&self) -> crate::schedule::LoopBinding {
        self.binding
    }
    pub fn header(&self) -> &crate::region::Product<crate::region::ValueDestination> {
        &self.header
    }
}

pub struct Construction<B: PhysicalDialect> {
    owner: OwnerToken,
    storage: TopologyBuilder,
    kernels: Vec<Kernel<B>>,
    kernel_state: internals::KernelState<B>,
    schedule: ScheduleConstruction<B>,
}

impl<B: PhysicalDialect> Construction<B> {
    pub fn new(
        arena: &mut ExprArena,
        disjoint: Vec<(ParameterId, ParameterId)>,
        imported_allowed: bool,
        resources: usize,
    ) -> Self {
        let owner = OwnerToken::fresh();
        let zero = arena.nat(0);
        Self {
            owner,
            storage: TopologyBuilder::new(owner, disjoint, imported_allowed),
            kernels: vec![],
            kernel_state: internals::KernelState::new(owner, 0, zero, resources),
            schedule: ScheduleConstruction::new(owner),
        }
    }
    pub fn storage(&self) -> &TopologyBuilder {
        &self.storage
    }
    pub fn storage_mut(&mut self) -> &mut TopologyBuilder {
        &mut self.storage
    }
    pub fn kernels(&self) -> &[Kernel<B>] {
        &self.kernels
    }
    pub fn schedule_state(&mut self) -> &mut ScheduleConstruction<B> {
        &mut self.schedule
    }
    pub fn view(&self, index: u32, representation: RepresentationId) -> AnyBufferView {
        let layout = self
            .storage
            .views()
            .get(index as usize)
            .expect("view is outside this construction");
        assert_eq!(
            layout.representation, representation,
            "view representation differs from its layout"
        );
        AnyBufferView::new(self.owner, index, representation)
    }
    pub fn allocation(&self, index: u32) -> GlobalAllocationId {
        assert!(
            index < self.storage.allocation_count(),
            "allocation is outside this construction"
        );
        GlobalAllocationId::new(self.owner, index)
    }
    pub fn assert_view(&self, view: AnyBufferView) {
        self.storage.view_layout(view);
    }
    pub fn assert_slot(&self, slot: AnyScalarSlot) {
        assert_eq!(
            slot.owner(),
            self.owner,
            "slot belongs to another construction"
        );
    }
    pub fn portable_kernel<'a>(
        &'a mut self,
        arena: &'a mut ExprArena,
        device_info: &'a B::DeviceInfo,
        resources: &'a [AddressableResourceClass],
        vectors: &'a VectorSupport,
    ) -> internals::PortableBuilder<'a, B> {
        internals::open_portable(
            self.owner,
            arena,
            &self.storage,
            &self.schedule,
            &mut self.kernels,
            &mut self.kernel_state,
            device_info,
            resources,
            vectors,
        )
    }
    /// Reborrow the same unfinished kernel after a construction pause.
    pub fn resume_portable_kernel<'a>(
        &'a mut self,
        arena: &'a mut ExprArena,
        device_info: &'a B::DeviceInfo,
        resources: &'a [AddressableResourceClass],
        vectors: &'a VectorSupport,
        cursor: internals::PortableCursor,
    ) -> internals::PortableBuilder<'a, B> {
        internals::resume_portable(
            self.owner,
            arena,
            &self.storage,
            &self.schedule,
            &mut self.kernels,
            &mut self.kernel_state,
            device_info,
            resources,
            vectors,
            cursor,
        )
    }

    pub fn schedule<'a>(
        &'a mut self,
        arena: &'a mut ExprArena,
        region: u32,
    ) -> ScheduleBuilder<'a, B> {
        self.schedule
            .builder_at(arena, self.storage.views(), region)
    }
    pub fn may_overlap_views(&self, a: AnyBufferView, b: AnyBufferView) -> bool {
        self.storage.may_overlap_views(&self.schedule, a, b)
    }

    pub fn bind_argument_tensor(
        &mut self,
        arena: &mut ExprArena,
        source: AnyBufferView,
    ) -> AnyBufferView {
        let layout = self.storage.view_layout(source).clone();
        assert!(
            matches!(layout.base, crate::storage::ViewBase::Allocation(id)
            if matches!(self.storage.allocation_kind(id), GlobalBufferKind::Argument { .. }))
        );
        let mut values = |rank| {
            (0..rank)
                .map(|_| {
                    let slot = self
                        .schedule
                        .quantity_slot(arena, crate::schedule::HostQuantityKind::Natural);
                    arena.nat_symbol(slot.symbol())
                })
                .collect::<Vec<_>>()
        };
        // Admission already validates argument axes against this instantiated contract.
        // Only the physical strides are discovered from the actual backing.
        let strides = values(layout.strides.len());
        let result =
            self.storage
                .region_view(arena, layout.representation, layout.extents, strides);
        self.schedule(arena, 0).bind_argument_tensor(source, result);
        result
    }

    /// Define one stored tensor value only on successful reached acquisition.
    pub fn begin_tensor_instance(
        &mut self,
        arena: &mut ExprArena,
        region: u32,
        source: AnyBufferView,
    ) -> AnyBufferView {
        assert!(
            matches!(
                self.storage.view_layout(source).mapping,
                crate::storage::ViewMapping::WholeAllocation
            ),
            "reached tensor creation requires allocation-owned geometry"
        );
        // The instance's geometry is its allocation's geometry: the same
        // extent and stride expressions, evaluated where the instance is
        // acquired. Every operand of those expressions is defined once per
        // visit of its region (call values, target constants, decisions,
        // loop binders, and single-assignment slots), and a tensor value only
        // leaves the visit that acquired it through a branch or repeat product,
        // whose destination owns fresh geometry slots. So the expressions keep
        // their acquired values for as long as this instance is in scope, and
        // every obligation over the instance is stated over its source.
        let result = self.storage.instance_view(arena, source);
        self.schedule(arena, region)
            .begin_allocation_instance(source, result);
        result
    }

    fn value_destinations(
        &mut self,
        arena: &mut ExprArena,
        source: &crate::region::Product<crate::region::ValueOperand>,
    ) -> crate::region::Product<crate::region::ValueDestination> {
        use crate::region::{ValueDestination, ValueOperand};
        source.map(&mut |value| match *value {
            ValueOperand::Scalar(value) => {
                ValueDestination::Scalar(self.schedule.slot_any(arena, value.kind()))
            }
            ValueOperand::Quantity(value) => {
                ValueDestination::Quantity(self.schedule.quantity_slot(arena, value.kind()))
            }
            ValueOperand::Tensor(view) => {
                let layout = self.storage.view_layout(view).clone();
                let mut geometry = |rank: usize| {
                    (0..rank)
                        .map(|_| {
                            let slot = self
                                .schedule
                                .quantity_slot(arena, crate::schedule::HostQuantityKind::Natural);
                            arena.nat_symbol(slot.symbol())
                        })
                        .collect::<Vec<_>>()
                };
                let extents = geometry(layout.extents.len());
                let strides = geometry(layout.strides.len());
                ValueDestination::Tensor(self.storage.region_view(
                    arena,
                    layout.representation,
                    extents,
                    strides,
                ))
            }
        })
    }

    pub fn begin_value_repeat(
        &mut self,
        arena: &mut ExprArena,
        parent: u32,
        start: NatExpr,
        end: NatExpr,
        visits: crate::schedule::RepeatVisits,
        initial: crate::region::Product<crate::region::ValueOperand>,
    ) -> RepeatConstruction {
        if visits == crate::schedule::RepeatVisits::Independent {
            let mut carried = 0usize;
            initial.visit(&mut |_| carried += 1);
            assert_eq!(carried, 0, "independent visits carry no products");
        }
        let (body, binding) = self
            .schedule
            .begin_repeat(arena, parent, start, end, visits);
        self.schedule.open_repeat_products(body);
        let header = self.value_destinations(arena, &initial);
        let result = self.value_destinations(arena, &initial);
        RepeatConstruction {
            body,
            binding,
            initial,
            header,
            result,
        }
    }

    pub fn finish_value_branch(
        &mut self,
        arena: &mut ExprArena,
        parent: u32,
        then_region: u32,
        then_values: crate::region::Product<crate::region::ValueOperand>,
        else_values: crate::region::Product<crate::region::ValueOperand>,
    ) -> crate::region::Product<crate::region::ValueDestination> {
        use crate::region::{BranchResult, Product, ValueDestination, ValueOperand};
        fn combine(
            a: Product<ValueOperand>,
            b: Product<ValueOperand>,
            destination: Product<ValueDestination>,
            storage: &TopologyBuilder,
        ) -> Product<BranchResult> {
            match (a, b, destination) {
                (Product::Unit, Product::Unit, Product::Unit) => Product::Unit,
                (Product::Leaf(a), Product::Leaf(b), Product::Leaf(result)) => {
                    match (a, b) {
                        (ValueOperand::Tensor(a), ValueOperand::Tensor(b)) => {
                            assert_eq!(
                                a.representation(),
                                b.representation(),
                                "branch tensor representation changed"
                            );
                            assert_eq!(
                                storage.view_layout(a).extents.len(),
                                storage.view_layout(b).extents.len(),
                                "branch tensor rank changed"
                            );
                        }
                        (ValueOperand::Scalar(a), ValueOperand::Scalar(b)) => {
                            assert_eq!(a.kind(), b.kind(), "branch scalar kind changed")
                        }
                        (ValueOperand::Quantity(a), ValueOperand::Quantity(b)) => {
                            assert_eq!(a.kind(), b.kind(), "branch quantity kind changed")
                        }
                        _ => panic!("branch result leaf kind changed"),
                    }
                    Product::Leaf(BranchResult {
                        then_value: a,
                        else_value: b,
                        result,
                    })
                }
                (Product::Range(a, b), Product::Range(c, d), Product::Range(e, f)) => {
                    Product::Range(
                        Box::new(combine(*a, *c, *e, storage)),
                        Box::new(combine(*b, *d, *f, storage)),
                    )
                }
                (Product::Tuple(a), Product::Tuple(b), Product::Tuple(c)) => {
                    assert_eq!(a.len(), b.len());
                    assert_eq!(a.len(), c.len());
                    Product::Tuple(
                        a.into_iter()
                            .zip(b)
                            .zip(c)
                            .map(|((a, b), c)| combine(a, b, c, storage))
                            .collect(),
                    )
                }
                _ => panic!("branch result product changed shape"),
            }
        }
        let destination = self.value_destinations(arena, &then_values);
        let products = combine(then_values, else_values, destination.clone(), &self.storage);
        self.schedule
            .finish_branch_products(parent, then_region, products);
        destination
    }

    pub fn finish_value_repeat(
        &mut self,
        repeat: RepeatConstruction,
        backedge: crate::region::Product<crate::region::ValueOperand>,
    ) -> crate::region::Product<crate::region::ValueDestination> {
        use crate::region::{Product, RepeatCarry, ValueDestination, ValueOperand};
        fn combine(
            initial: Product<ValueOperand>,
            header: Product<ValueDestination>,
            backedge: Product<ValueOperand>,
            result: Product<ValueDestination>,
            storage: &TopologyBuilder,
        ) -> Product<RepeatCarry> {
            match (initial, header, backedge, result) {
                (Product::Unit, Product::Unit, Product::Unit, Product::Unit) => Product::Unit,
                (
                    Product::Leaf(initial),
                    Product::Leaf(header),
                    Product::Leaf(backedge),
                    Product::Leaf(result),
                ) => {
                    match (initial, header, backedge, result) {
                        (
                            ValueOperand::Scalar(a),
                            ValueDestination::Scalar(h),
                            ValueOperand::Scalar(b),
                            ValueDestination::Scalar(r),
                        ) => {
                            assert_eq!(a.kind(), b.kind(), "repeat scalar kind changed");
                            assert_eq!(a.kind(), h.kind());
                            assert_eq!(a.kind(), r.kind());
                        }
                        (
                            ValueOperand::Quantity(a),
                            ValueDestination::Quantity(h),
                            ValueOperand::Quantity(b),
                            ValueDestination::Quantity(r),
                        ) => {
                            assert_eq!(a.kind(), b.kind(), "repeat quantity kind changed");
                            assert_eq!(a.kind(), h.kind());
                            assert_eq!(a.kind(), r.kind());
                        }
                        (
                            ValueOperand::Tensor(a),
                            ValueDestination::Tensor(_),
                            ValueOperand::Tensor(b),
                            ValueDestination::Tensor(_),
                        ) => {
                            assert_eq!(
                                a.representation(),
                                b.representation(),
                                "repeat tensor representation changed"
                            );
                            assert_eq!(
                                storage.view_layout(a).extents.len(),
                                storage.view_layout(b).extents.len(),
                                "repeat tensor rank changed"
                            );
                        }
                        _ => panic!("repeat leaf kind changed"),
                    }
                    Product::Leaf(RepeatCarry {
                        initial,
                        header,
                        backedge,
                        result,
                    })
                }
                (
                    Product::Range(a, b),
                    Product::Range(c, d),
                    Product::Range(e, f),
                    Product::Range(g, h),
                ) => Product::Range(
                    Box::new(combine(*a, *c, *e, *g, storage)),
                    Box::new(combine(*b, *d, *f, *h, storage)),
                ),
                (Product::Tuple(a), Product::Tuple(b), Product::Tuple(c), Product::Tuple(d)) => {
                    assert_eq!(a.len(), b.len());
                    assert_eq!(a.len(), c.len());
                    assert_eq!(a.len(), d.len());
                    Product::Tuple(
                        a.into_iter()
                            .zip(b)
                            .zip(c)
                            .zip(d)
                            .map(|(((a, b), c), d)| combine(a, b, c, d, storage))
                            .collect(),
                    )
                }
                _ => panic!("repeat result product changed shape"),
            }
        }
        let result = repeat.result.clone();
        let carries = combine(
            repeat.initial,
            repeat.header,
            backedge,
            repeat.result,
            &self.storage,
        );
        self.schedule.finish_repeat_products(repeat.body, carries);
        result
    }

    pub fn import(
        &mut self,
        arena: &mut ExprArena,
        region: u32,
        child: ImportableExecutableIr<B>,
        forced_slots: &[(u32, AnyScalarSlot)],
    ) -> ImportedBindings {
        let child = child.0;
        let ExecutableIr {
            owner: _,
            storage,
            kernels,
            schedule,
            // Import reconstructs child-private allocations in the parent and
            // therefore invalidates the child's physical reuse mapping. The
            // parent derives fresh liveness, slots, and obligations after the
            // combined schedule closes.
            allocation_constraints: _,
        } = child;
        let view_map = self.storage.import(arena, storage, &[]);
        let mut child = internals::arena_into_kernels(kernels);
        let ids: Vec<_> = (0..child.len())
            .map(|offset| {
                crate::kernel::KernelId::new(
                    self.owner,
                    u32::try_from(self.kernels.len() + offset).expect("kernel ordinal overflow"),
                )
            })
            .collect();
        let imported = self
            .schedule
            .import(arena, schedule, &ids, &view_map, forced_slots);
        for (offset, kernel) in child.iter_mut().enumerate() {
            internals::data_mut(kernel).rebrand(
                self.owner,
                ids[offset].index(),
                |view| view_map[view.index as usize],
                |slot| imported.slots[slot.index as usize],
            );
        }
        self.kernels.extend(child);
        self.schedule.append_imported_at(region, imported)
    }
    pub fn local_allocations(&self) -> LocalAllocationTopology {
        local_allocations(&self.kernels)
    }
    /// Closes every mutable IR table as one consuming transition. The returned
    /// phase has no mutation API, so closed storage, kernels, and schedule
    /// cannot subsequently diverge.
    ///
    /// ```compile_fail
    /// use seismic_ir::{construction::SealedConstruction, target::PhysicalDialect};
    /// fn cannot_mutate<B: PhysicalDialect>(mut closed: SealedConstruction<B>) {
    ///     closed.storage_mut();
    /// }
    /// ```
    pub fn close(self, token: ClosedSchedule) -> SealedConstruction<B> {
        self.kernel_state.assert_closed();
        let schedule = self.schedule.finish(token);
        SealedConstruction {
            owner: self.owner,
            storage: self.storage,
            kernels: self.kernels,
            schedule,
        }
    }
}

/// Structurally closed executable tables, before schedule-derived allocation
/// facts have been calculated.
pub struct SealedConstruction<B: PhysicalDialect> {
    owner: OwnerToken,
    storage: TopologyBuilder,
    kernels: Vec<Kernel<B>>,
    schedule: ParametricSchedule<B>,
}

impl<B: PhysicalDialect> SealedConstruction<B> {
    pub fn storage(&self) -> &TopologyBuilder {
        &self.storage
    }
    pub fn kernels(&self) -> &[Kernel<B>] {
        &self.kernels
    }
    pub fn schedule(&self) -> &ParametricSchedule<B> {
        &self.schedule
    }
    pub fn local_allocations(&self) -> LocalAllocationTopology {
        local_allocations(&self.kernels)
    }

    /// Establish bounded semantic launch scopes before deriving liveness,
    /// scratch allocation, resource predicates, or executable identity. Imported
    /// child launches already own their scopes and are never rewritten twice.
    pub fn normalize_launches(
        mut self,
        arena: &mut ExprArena,
        maximum_grid_x: u64,
        natural_bits: u32,
    ) -> Result<NormalizedConstruction<B>, crate::schedule::LaunchNormalizationError> {
        if maximum_grid_x == 0 || !(1..=64).contains(&natural_bits) {
            return Err(crate::schedule::LaunchNormalizationError::InvalidTargetLimits);
        }
        let launches = self
            .schedule
            .launches()
            .iter()
            .enumerate()
            .filter(|(_, launch)| launch.logical_base.is_some())
            .map(|(ordinal, _)| self.schedule.launch_id(ordinal as u32))
            .collect::<Vec<_>>();
        for launch in launches {
            self.schedule
                .chunk_semantic_launch(arena, launch, maximum_grid_x, natural_bits)?;
        }
        Ok(NormalizedConstruction { sealed: self })
    }
}

/// The same construction after launch normalization. Only this phase can derive
/// allocation facts; no subsequent phase can rewrite its schedule.
///
/// ```compile_fail
/// use seismic_ir::{construction::SealedConstruction, target::PhysicalDialect};
/// fn cannot_skip_normalization<B: PhysicalDialect>(sealed: SealedConstruction<B>) {
///     sealed.analyze_allocations();
/// }
/// ```
///
/// ```compile_fail
/// use seismic_ir::{construction::NormalizedConstruction, target::PhysicalDialect};
/// use seismic_lang::expr::ExprArena;
/// fn cannot_normalize_twice<B: PhysicalDialect>(normalized: NormalizedConstruction<B>, arena: &mut ExprArena) {
///     normalized.normalize_launches(arena, 8, 64).unwrap();
/// }
/// ```
pub struct NormalizedConstruction<B: PhysicalDialect> {
    sealed: SealedConstruction<B>,
}

impl<B: PhysicalDialect> NormalizedConstruction<B> {
    /// Derives policy-neutral lifetime and compatibility facts. This consumes
    /// the closed construction so a later physical plan can only be applied to
    /// the exact tables from which these facts were derived.
    pub fn analyze_allocations(self) -> AnalyzedConstruction<B> {
        let mut sealed = self.sealed;
        fn publications(
            steps: &[crate::schedule::ScheduleStep],
            output: &mut Vec<crate::storage::ResultViewPublication>,
        ) {
            use crate::schedule::ScheduleStep;
            for step in steps {
                match step {
                    ScheduleStep::PublishTensor {
                        view, path, bytes, ..
                    } => output.push(crate::storage::ResultViewPublication {
                        view: *view,
                        path: path.clone(),
                        bytes: *bytes,
                    }),
                    ScheduleStep::Imported { body, .. } | ScheduleStep::Repeat { body, .. } => {
                        publications(body, output)
                    }
                    ScheduleStep::If {
                        then_steps,
                        else_steps,
                        ..
                    } => {
                        publications(then_steps, output);
                        publications(else_steps, output);
                    }
                    _ => {}
                }
            }
        }
        let mut result_views = Vec::new();
        publications(sealed.schedule.steps(), &mut result_views);
        sealed.storage.set_result_publications(result_views);
        let mut uses = vec![Vec::new(); sealed.storage.allocation_count() as usize];
        for (view, at) in sealed.schedule.direct_view_uses() {
            for allocation in sealed
                .schedule
                .backing_allocations(sealed.storage.views(), *view)
            {
                uses[allocation.index() as usize].push(at.clone());
            }
        }
        for (launch_id, at) in sealed.schedule.launch_uses() {
            let launch = sealed.schedule.launch(*launch_id);
            let kernel = sealed
                .kernels
                .get(launch.kernel.index() as usize)
                .expect("launch kernel was closed into this construction");
            for binding in &kernel.interface().bindings {
                for allocation in sealed
                    .schedule
                    .backing_allocations(sealed.storage.views(), binding.view)
                {
                    uses[allocation.index() as usize].push(at.clone());
                }
            }
        }
        let liveness = uses
            .into_iter()
            .map(AllocationLiveness::new)
            .collect::<Vec<_>>();
        let instances = sealed.schedule.allocation_instances(
            sealed.storage.views(),
            sealed.storage.allocation_count() as usize,
        );
        fn definitions(
            steps: &[crate::schedule::ScheduleStep],
            views: &[crate::storage::BufferViewLayout],
            reached: &mut std::collections::BTreeSet<u32>,
        ) {
            use crate::schedule::ScheduleStep;
            for step in steps {
                match step {
                    ScheduleStep::BeginAllocationInstance { source: view, .. } => {
                        if let crate::storage::ViewBase::Allocation(id) =
                            views[view.index() as usize].base
                        {
                            reached.insert(id.index());
                        }
                    }
                    ScheduleStep::Imported { body, .. } | ScheduleStep::Repeat { body, .. } => {
                        definitions(body, views, reached)
                    }
                    ScheduleStep::If {
                        then_steps,
                        else_steps,
                        ..
                    } => {
                        definitions(then_steps, views, reached);
                        definitions(else_steps, views, reached);
                    }
                    _ => {}
                }
            }
        }
        let mut reached = std::collections::BTreeSet::new();
        definitions(
            sealed.schedule.steps(),
            sealed.storage.views(),
            &mut reached,
        );
        let published = sealed
            .storage
            .result_views()
            .iter()
            .flat_map(|publication| {
                sealed
                    .schedule
                    .backing_allocations(sealed.storage.views(), publication.view)
            })
            .map(|allocation| allocation.index())
            .collect::<std::collections::BTreeSet<_>>();
        let acquisitions = (0..sealed.storage.allocation_count())
            .map(|index| {
                let allocation = GlobalAllocationId::new(sealed.owner, index);
                if matches!(
                    sealed.storage.allocation_kind(allocation),
                    GlobalBufferKind::Arena
                ) && reached.contains(&index)
                {
                    AllocationAcquisition::Reached
                } else {
                    AllocationAcquisition::Invocation
                }
            })
            .collect::<Vec<_>>();
        let candidates: Vec<_> = (0..sealed.storage.allocation_count())
            .map(|index| GlobalAllocationId::new(sealed.owner, index))
            .filter(|id| {
                matches!(sealed.storage.allocation_kind(*id), GlobalBufferKind::Arena)
                    && instances[id.index() as usize] == 1
            })
            .collect();
        let intervals: Vec<_> = candidates
            .iter()
            .map(|candidate| schedule_interval(&liveness[candidate.index() as usize]))
            .collect();
        let mut relations = Vec::new();
        for (right_ordinal, &right) in candidates.iter().enumerate() {
            for (left_ordinal, &left) in candidates[..right_ordinal].iter().enumerate() {
                relations.push(AllocationRelation {
                    left,
                    right,
                    storage_compatible: acquisitions[left.index() as usize]
                        == acquisitions[right.index() as usize]
                        && reuse_compatible(&sealed.storage, left, right),
                    lifetimes_interfere: published.contains(&left.index())
                        || published.contains(&right.index())
                        || lifetimes_interfere(
                            &liveness[left.index() as usize],
                            &intervals[left_ordinal],
                            &liveness[right.index() as usize],
                            &intervals[right_ordinal],
                        ),
                });
            }
        }
        AnalyzedConstruction {
            closed: sealed,
            liveness,
            instances,
            acquisitions,
            arena_allocations: candidates,
            relations,
        }
    }
}

/// A pair of arena allocations and the complete structural facts needed to
/// decide whether a common physical slot is permitted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationRelation {
    left: GlobalAllocationId,
    right: GlobalAllocationId,
    storage_compatible: bool,
    lifetimes_interfere: bool,
}
impl AllocationRelation {
    pub fn left(&self) -> GlobalAllocationId {
        self.left
    }
    pub fn right(&self) -> GlobalAllocationId {
        self.right
    }
    pub fn storage_compatible(&self) -> bool {
        self.storage_compatible
    }
    pub fn lifetimes_interfere(&self) -> bool {
        self.lifetimes_interfere
    }
    pub fn may_share_slot(&self) -> bool {
        self.storage_compatible && !self.lifetimes_interfere
    }
}

/// Closed IR plus schedule-derived, policy-neutral allocation facts.
pub struct AnalyzedConstruction<B: PhysicalDialect> {
    closed: SealedConstruction<B>,
    liveness: Vec<AllocationLiveness>,
    instances: Vec<u32>,
    acquisitions: Vec<AllocationAcquisition>,
    arena_allocations: Vec<GlobalAllocationId>,
    relations: Vec<AllocationRelation>,
}
impl<B: PhysicalDialect> AnalyzedConstruction<B> {
    pub fn storage(&self) -> &TopologyBuilder {
        self.closed.storage()
    }
    pub fn kernels(&self) -> &[Kernel<B>] {
        self.closed.kernels()
    }
    pub fn schedule(&self) -> &ParametricSchedule<B> {
        self.closed.schedule()
    }
    pub fn local_allocations(&self) -> LocalAllocationTopology {
        self.closed.local_allocations()
    }
    pub fn liveness(&self) -> &[AllocationLiveness] {
        &self.liveness
    }
    /// Arena-backed allocations that may be assigned a symbolic physical-slot
    /// choice by an optimization owner.
    pub fn arena_allocations(&self) -> &[GlobalAllocationId] {
        &self.arena_allocations
    }
    pub fn allocation_relations(&self) -> &[AllocationRelation] {
        &self.relations
    }

    /// Applies a supplied symbolic storage plan to this exact analysis.
    /// Allocations omitted from the plan remain physically distinct. Only
    /// arena allocations may receive symbolic slot choices.
    pub fn apply_allocation_plan(
        self,
        arena: &mut ExprArena,
        plan: AllocationPlan,
    ) -> StoragePlannedConstruction<B> {
        let mut slots = vec![None; self.closed.storage.allocation_count() as usize];
        for assignment in plan.slot_choices {
            let allocation = assignment.allocation;
            let decision = assignment.slot_choice;
            assert_eq!(
                allocation.owner(),
                self.closed.owner,
                "allocation plan belongs to another construction"
            );
            assert!(
                matches!(
                    self.closed.storage.allocation_kind(allocation),
                    GlobalBufferKind::Arena
                ),
                "only arena allocations can use symbolic reuse slots"
            );
            assert_eq!(
                self.instances[allocation.index() as usize],
                1,
                "multi-instance allocation cannot share a reuse slot"
            );
            let slot = &mut slots[allocation.index() as usize];
            assert!(slot.is_none(), "allocation has multiple reuse assignments");
            *slot = Some(decision);
        }
        let mut mandatory_constraints = Vec::new();
        for relation in &self.relations {
            if relation.may_share_slot() {
                continue;
            }
            let Some(left) = slots[relation.left.index() as usize] else {
                continue;
            };
            let Some(right) = slots[relation.right.index() as usize] else {
                continue;
            };
            let left_values = arena.decision_domain(left).values().to_vec();
            let right_values = arena.decision_domain(right).values().to_vec();
            for value in left_values {
                if right_values.binary_search(&value).is_ok() {
                    let left_is = arena.decision_is(left, value);
                    let right_is = arena.decision_is(right, value);
                    let both = arena.all(&[left_is, right_is]);
                    mandatory_constraints.push(arena.not(both));
                }
            }
        }
        StoragePlannedConstruction {
            analyzed: self,
            slots,
            mandatory_constraints,
        }
    }
}

/// One arena allocation whose physical slot is selected by a finite decision.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AllocationSlotChoice {
    allocation: GlobalAllocationId,
    slot_choice: DecisionId,
}
impl AllocationSlotChoice {
    pub fn new(allocation: GlobalAllocationId, slot_choice: DecisionId) -> Self {
        Self {
            allocation,
            slot_choice,
        }
    }
}

/// Compiler-supplied symbolic storage choices. An allocation absent from this
/// plan retains its own physical storage.
#[derive(Default)]
pub struct AllocationPlan {
    slot_choices: Vec<AllocationSlotChoice>,
}
impl AllocationPlan {
    pub fn distinct() -> Self {
        Self::default()
    }
    pub fn new(slot_choices: impl IntoIterator<Item = AllocationSlotChoice>) -> Self {
        Self {
            slot_choices: slot_choices.into_iter().collect(),
        }
    }
}

/// Fully analyzed construction with a supplied symbolic storage plan attached.
pub struct StoragePlannedConstruction<B: PhysicalDialect> {
    analyzed: AnalyzedConstruction<B>,
    slots: Vec<Option<DecisionId>>,
    mandatory_constraints: Vec<BoolExpr>,
}
impl<B: PhysicalDialect> StoragePlannedConstruction<B> {
    pub fn storage(&self) -> &TopologyBuilder {
        self.analyzed.storage()
    }
    pub fn kernels(&self) -> &[Kernel<B>] {
        self.analyzed.kernels()
    }
    pub fn schedule(&self) -> &ParametricSchedule<B> {
        self.analyzed.schedule()
    }
    pub fn local_allocations(&self) -> LocalAllocationTopology {
        self.analyzed.local_allocations()
    }
    pub fn liveness(&self) -> &[AllocationLiveness] {
        self.analyzed.liveness()
    }
    pub fn slots(&self) -> &[Option<DecisionId>] {
        &self.slots
    }
    pub fn mandatory_constraints(&self) -> &[BoolExpr] {
        &self.mandatory_constraints
    }

    pub fn finish(self) -> ExecutableIr<B> {
        let SealedConstruction {
            owner,
            storage,
            kernels,
            schedule,
        } = self.analyzed.closed;
        let executable = ExecutableIr {
            owner,
            storage: storage.close(
                self.analyzed.liveness,
                self.slots,
                self.analyzed.instances,
                self.analyzed.acquisitions,
            ),
            kernels: internals::arena_from_kernels(owner, kernels),
            schedule,
            allocation_constraints: self.mandatory_constraints,
        };
        executable.assert_coordinated();
        executable
    }
}

/// One authoritative executable IR. Its component tables are intentionally not
/// independently extractable, so schedules, kernels, and storage cannot be
/// recombined across owners after closure.
pub struct ExecutableIr<B: PhysicalDialect> {
    owner: OwnerToken,
    storage: GlobalAllocationTopology,
    kernels: KernelArena<B>,
    schedule: ParametricSchedule<B>,
    allocation_constraints: Vec<BoolExpr>,
}

/// Why a closed executable cannot be structurally spliced into a parent.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImportabilityError {
    /// Root ABI allocations require explicit semantic bindings that the
    /// structural splice operation does not accept.
    RootAllocation { allocation: u32 },
    /// Root result publications belong to the child's external ABI and cannot
    /// silently become publications of the parent.
    ResultPublications,
}

/// An executable whose storage and publication shape permits structural
/// splicing. Construction is only through [`ExecutableIr::into_importable`].
pub struct ImportableExecutableIr<B: PhysicalDialect>(ExecutableIr<B>);

impl<B: PhysicalDialect> ExecutableIr<B> {
    /// Derives all launch resources from this exact normalized structure and
    /// immutable target rules. No independently assembled resource tables enter closure.
    pub fn close_execution(
        mut self,
        arena: &mut ExprArena,
        policy: crate::physical_target::LocalRealizationPolicy,
        abi: &impl crate::physical_target::KernelAbiModel<B>,
    ) -> crate::execution::ClosedExecutableIr<B> {
        self.storage.derive_reservations(arena, &self.schedule);
        crate::execution::ClosedExecutableIr::new(self, arena, policy, abi)
    }

    pub fn storage(&self) -> &GlobalAllocationTopology {
        &self.storage
    }
    pub fn kernels(&self) -> &KernelArena<B> {
        &self.kernels
    }
    pub fn schedule(&self) -> &ParametricSchedule<B> {
        &self.schedule
    }
    /// Mandatory implications of the attached symbolic allocation slots.
    /// Planning must include these in the executable's hard constraints.
    pub fn allocation_constraints(&self) -> &[BoolExpr] {
        &self.allocation_constraints
    }
    pub fn local_allocations(&self) -> LocalAllocationTopology {
        LocalAllocationTopology::new(
            self.kernels
                .kernels()
                .map(|(_, kernel)| kernel.locals().to_vec())
                .collect(),
        )
    }

    /// Converts a closed executable into the narrower artifact accepted by
    /// structural child import. Root arguments/results require a separate
    /// binding contract and root publications require ABI composition, neither
    /// of which this operation pretends to provide.
    pub fn into_importable(self) -> Result<ImportableExecutableIr<B>, ImportabilityError> {
        if let Some((allocation, _)) =
            self.storage
                .allocations()
                .iter()
                .enumerate()
                .find(|(_, allocation)| {
                    matches!(
                        allocation.kind,
                        GlobalBufferKind::Argument { .. } | GlobalBufferKind::Result { .. }
                    )
                })
        {
            return Err(ImportabilityError::RootAllocation {
                allocation: allocation as u32,
            });
        }
        if !self.storage.result_views().is_empty() {
            return Err(ImportabilityError::ResultPublications);
        }
        Ok(ImportableExecutableIr(self))
    }

    fn assert_coordinated(&self) {
        assert_eq!(
            self.schedule.owner(),
            self.owner,
            "schedule owner differs from executable owner"
        );
        assert_eq!(
            self.storage.owner(),
            self.owner,
            "storage owner differs from executable owner"
        );
        assert_eq!(
            internals::arena_owner(&self.kernels),
            self.owner,
            "kernel owner differs from executable owner"
        );
        for launch in self.schedule.launches() {
            self.kernels.kernel(launch.kernel);
        }
        for (view, _) in self.schedule.direct_view_uses() {
            self.storage.view(*view);
        }
        for (_, kernel) in self.kernels.kernels() {
            for binding in &kernel.interface().bindings {
                self.storage.view(binding.view);
            }
        }
    }
}

fn local_allocations<B: PhysicalDialect>(kernels: &[Kernel<B>]) -> LocalAllocationTopology {
    LocalAllocationTopology::new(
        kernels
            .iter()
            .map(|kernel| kernel.locals().to_vec())
            .collect(),
    )
}

fn reuse_compatible(
    storage: &TopologyBuilder,
    left_id: GlobalAllocationId,
    right_id: GlobalAllocationId,
) -> bool {
    if storage.allocation_alignment(left_id) != storage.allocation_alignment(right_id) {
        return false;
    }
    let representations = |allocation: GlobalAllocationId| {
        let mut values: Vec<_> = storage
            .views()
            .iter()
            .filter_map(|view| {
                (view.base == crate::storage::ViewBase::Allocation(allocation))
                    .then_some(view.representation)
            })
            .collect();
        values.sort();
        values.dedup();
        values
    };
    representations(left_id) == representations(right_id)
}
struct ScheduleInterval {
    min: Vec<u32>,
    max: Vec<u32>,
}

fn schedule_interval(liveness: &AllocationLiveness) -> ScheduleInterval {
    let mut points = liveness.uses().iter().map(schedule_point);
    let first = points
        .next()
        .expect("arena allocation has no structured schedule use");
    let mut min = first.clone();
    let mut max = first;
    for point in points {
        if point < min {
            min = point;
        } else if point > max {
            max = point;
        }
    }
    ScheduleInterval { min, max }
}

fn lifetimes_interfere(
    left: &AllocationLiveness,
    left_interval: &ScheduleInterval,
    right: &AllocationLiveness,
    right_interval: &ScheduleInterval,
) -> bool {
    if left_interval.max < right_interval.min || right_interval.max < left_interval.min {
        return false;
    }
    !left
        .uses()
        .iter()
        .all(|a| right.uses().iter().all(|b| mutually_exclusive(a, b)))
}

fn schedule_point(at: &crate::storage::ScheduleUse) -> Vec<u32> {
    let mut point = Vec::with_capacity(at.region.len() + 1);
    for edge in &at.region {
        let parent_ordinal = match edge {
            crate::storage::ScheduleRegionEdge::IfThen { parent_ordinal, .. }
            | crate::storage::ScheduleRegionEdge::IfElse { parent_ordinal, .. }
            | crate::storage::ScheduleRegionEdge::RepeatBody { parent_ordinal, .. }
            | crate::storage::ScheduleRegionEdge::Imported { parent_ordinal, .. } => {
                *parent_ordinal
            }
        };
        point.push(parent_ordinal);
    }
    point.push(at.ordinal);
    point
}

fn mutually_exclusive(a: &crate::storage::ScheduleUse, b: &crate::storage::ScheduleUse) -> bool {
    for (left, right) in a.region.iter().zip(&b.region) {
        use crate::storage::ScheduleRegionEdge::*;
        match (left, right) {
            (IfThen { node: a, .. }, IfElse { node: b, .. })
            | (IfElse { node: a, .. }, IfThen { node: b, .. })
                if a == b =>
            {
                return true;
            }
            _ if left != right => return false,
            _ => {}
        }
    }
    false
}
