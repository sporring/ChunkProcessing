#[path = "../../../../tests/support/allocations.rs"]
pub(crate) mod allocations;
mod extrema;
mod keypoints;
mod planes;
mod pointwise;
mod slab_labels;
mod statistics;
mod surface;
mod volume;

#[test]
fn numerical_contract() {
    assert_eq!(crate::cp_v1_abi(), 3);
    assert_eq!(crate::cp_v1_api_revision(), 11);
}
