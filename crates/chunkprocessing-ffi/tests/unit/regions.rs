use super::*;
use crate::tests::allocations;

fn loan<T>(items: &mut [T]) -> Buffer {
    Buffer {
        data: items.as_mut_ptr().cast(),
        bytes: std::mem::size_of_val(items) as u64,
    }
}

#[test]
fn validate_every_owner_and_clear_metadata() {
    // All fields are integers, floats or raw pointers with a valid zero value.
    let mut request: RegionCall = unsafe { std::mem::zeroed() };
    let data: [u16; 35] = std::array::from_fn(|i| i as u16);
    let mut table: [Plane<u8>; 35] = std::array::from_fn(|i| Plane {
        data: data[i..].as_ptr().cast(),
        len: 1,
        z: i as u64,
    });
    let mut dst = [99u16; 35];
    request.shape = [35, 1, 1];
    request.output = request.shape;
    request.op = op::MAXIMUM;
    request.kind = 3;
    request.count = 35;
    request.owners = table.as_ptr();
    request.dst[0] = loan(&mut dst);
    let bytes = cp_v1_region_bytes(request.count);
    let mut workspace = vec![u64::MAX; bytes as usize / 8];
    request.metadata = loan(&mut workspace);
    // SAFETY: all arrays and the request live through the synchronous calls.
    // Malformed ranges are required to fail before any mutable access.
    unsafe {
        request.metadata.bytes -= 1;
        assert_eq!(cp_v1_region(&request), -1);
        request.metadata.bytes += 1;
        table[34].data = request.dst[0].data;
        assert_eq!(cp_v1_region(&request), -2);
        table[34].data = data[34..].as_ptr().cast();
        table[34].z = 33;
        assert_eq!(cp_v1_region(&request), -1);
        assert!(workspace.iter().all(|&x| x == 0));
        assert_eq!(dst, [99; 35]);
        table[34].z = 34;
        request.owners = table.as_ptr();
        let before = allocations::count();
        assert_eq!(cp_v1_region(&request), 0);
        assert_eq!(allocations::count(), before);
        assert_eq!(dst[..34], data[1..]);
        assert_eq!(dst[34], 34);
        assert!(workspace.iter().all(|&x| x == 0));
    }
}
