#[path = "../../../../tests/support/allocations.rs"]
pub(crate) mod allocations;
mod extrema;
mod keypoints;
mod planes;
mod pointwise;
mod reductions;
mod slab_labels;
mod volume;

#[test]
fn numerical_contract() {
    assert_eq!(crate::cp_v1_abi(), 1);
    assert_eq!(crate::cp_v1_api_revision(), 2);
}
