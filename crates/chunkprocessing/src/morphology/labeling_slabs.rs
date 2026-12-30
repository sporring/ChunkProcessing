//! Six-connected local scans and face joins. The caller owns every table.
use super::labeling::Label;
use crate::{region::Result, ImageError, Shape};

/// Count parent entries for a four-connected plane or six-connected slab, including background.
/// A checkerboard attains this bound because starts cannot share a face.
///
/// # Arguments
///
/// * `shape` — Logical image dimensions in array order, fastest axis last.
pub fn slab_parent_len<L: Label>(shape: impl Into<Shape<3>>) -> Result<usize> {
    let max = shape.into().elements()?.div_ceil(2);
    L::checked(max).ok_or(ImageError::Overflow)?;
    max.checked_add(1).ok_or(ImageError::Overflow)
}

/// Outcome of a plane scan. Both counts exclude the reserved zero slot.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LabelScan {
    /// Pass this count and the output plane to the next scan.
    Complete(usize),
    /// Preserve the prefix, grow to at least count + 1 and retry. No writes.
    Insufficient(usize),
}

// Zero represents an unlinked root, so a coordinator can append zeroed
// entries without filling an identity map. Check only traversed links.
// Strict descent rules out cycles even with corrupt caller storage.
#[inline]
fn find<L: Label>(parents: &mut [L], mut id: usize) -> Result<usize> {
    loop {
        let p = parents[id].index();
        if p == 0 {
            return Ok(id);
        }
        if p >= id {
            return Err(ImageError::Bounds);
        }
        let grand = parents[p];
        if grand.index() == 0 {
            return Ok(p);
        }
        if grand.index() >= p {
            return Err(ImageError::Bounds);
        }
        parents[id] = grand;
        id = grand.index();
    }
}

// Keep the winning root in the scan register. When neighboring rows
// overlap, storing that root avoids repeated joins on the same pair.
#[inline]
fn join<L: Label>(parents: &mut [L], selected: &mut usize, candidate: usize) -> Result<()> {
    if candidate != 0 && candidate != *selected {
        let other = find(parents, candidate)?;
        if *selected == 0 {
            *selected = other;
        } else if other != *selected {
            let first = other.min(*selected);
            parents[other.max(*selected)] = L::checked(first).ok_or(ImageError::Overflow)?;
            *selected = first;
        }
    }
    Ok(())
}

// The number of new IDs depends only on foreground occupancy. Count them
// before touching either mutable buffer when the worst case may not fit.
fn starts<L: Label>(width: usize, mask: &[u8], previous: &[L], used: usize) -> Result<usize> {
    let mut count = 0;
    for (y, row) in mask.chunks_exact(width).enumerate() {
        let mut left = 0;
        for (x, &v) in row.iter().enumerate() {
            let i = y * width + x;
            let back = if previous.is_empty() {
                0
            } else {
                previous[i].index()
            };
            if back > used {
                return Err(ImageError::Bounds);
            }
            count +=
                usize::from(v != 0 && left == 0 && (y == 0 || mask[i - width] == 0) && back == 0);
            left = v;
        }
    }
    Ok(count)
}

/// Label one XY mask plane and link its foreground to the previous plane using six-connectivity.
///
/// Start with empty previous labels and used = 0. Keep the unmodified
/// preceding output, returned count and parent prefix for each next plane.
/// On completion of the piece, call [compact_labels] then [remap_labels].
/// Discard mutable state on malformed input. [LabelScan::Insufficient]
/// leaves both buffers intact for retry.
///
/// # Arguments
///
/// * `mask` — One mask value per sample. Nonzero selects foreground.
/// * `previous` — Provisional labels of the preceding plane. Pass an empty slice to start a
///   piece.
/// * `shape` — Logical image dimensions in array order, fastest axis last.
/// * `used` — Highest provisional label already issued in this piece. Start at zero.
/// * `parents` — Mutable union-find table with entry zero reserved for background.
/// * `labels` — Writable label storage with one entry per pixel.
pub fn label_plane_into<L: Label>(
    mask: &[u8],
    previous: &[L],
    shape: Shape<2>,
    used: usize,
    parents: &mut [L],
    labels: &mut [L],
) -> Result<LabelScan> {
    let n = shape.elements()?;
    let width = shape.extents()[1] as usize;
    if mask.len() != n || labels.len() != n || (!previous.is_empty() && previous.len() != n) {
        return Err(ImageError::Buffer);
    }
    if used >= parents.len() {
        return Err(ImageError::Workspace);
    }
    if used != 0 && (previous.is_empty() || parents[0].index() != 0) {
        return Err(ImageError::Layout);
    }
    let limit = used
        .checked_add(n.div_ceil(2))
        .ok_or(ImageError::Overflow)?;
    if limit >= parents.len() || L::checked(limit).is_none() {
        let required = used + starts(width, mask, previous, used)?;
        L::checked(required).ok_or(ImageError::Overflow)?;
        if required >= parents.len() {
            return Ok(LabelScan::Insufficient(required));
        }
    }
    let zero = L::checked(0).ok_or(ImageError::Overflow)?;
    parents[0] = zero;
    let mut next = used;
    for (y, row) in mask.chunks_exact(width).enumerate() {
        let mut left = 0;
        for (x, &v) in row.iter().enumerate() {
            let i = y * width + x;
            let back = if previous.is_empty() {
                0
            } else {
                previous[i].index()
            };
            if back > used {
                return Err(ImageError::Bounds);
            }
            if v == 0 {
                labels[i] = zero;
                left = 0;
                continue;
            }
            if y != 0 {
                join(parents, &mut left, labels[i - width].index())?;
            }
            join(parents, &mut left, back)?;
            if left == 0 {
                next += 1;
                parents[next] = zero;
                left = next;
            }
            labels[i] = L::checked(left).ok_or(ImageError::Overflow)?;
        }
    }
    Ok(LabelScan::Complete(next))
}

/// Merge components that meet at the same XY position on adjacent slab faces.
///
/// Each offset counts all prior pieces' objects. Supply exactly the parent
/// prefix through the right piece, including zero. Zero newly appended
/// slots only. Keep earlier unions. Discard state on malformed contents.
///
/// # Arguments
///
/// * `left` — Compact labels on one boundary face.
/// * `left_offset` — Base added to nonzero labels on the left.
/// * `right` — Corresponding labels on the adjacent face.
/// * `right_offset` — Base added to nonzero labels on the right.
/// * `parents` — Mutable union-find table with entry zero reserved for background.
pub fn merge_label_faces<L: Label>(
    left: &[L],
    left_offset: usize,
    right: &[L],
    right_offset: usize,
    parents: &mut [L],
) -> Result<()> {
    if left.is_empty() || left.len() != right.len() {
        return Err(ImageError::Buffer);
    }
    if left_offset > right_offset || right_offset >= parents.len() || parents[0].index() != 0 {
        return Err(ImageError::Bounds);
    }
    let left_count = right_offset - left_offset;
    let right_count = parents.len() - 1 - right_offset;
    let mut last = (0, 0);
    for (&a, &b) in left.iter().zip(right) {
        let pair = (a.index(), b.index());
        if pair.0 > left_count || pair.1 > right_count {
            return Err(ImageError::Bounds);
        }
        if pair.0 != 0 && pair.1 != 0 && pair != last {
            let mut selected = find(parents, left_offset + pair.0)?;
            join(parents, &mut selected, right_offset + pair.1)?;
            last = pair;
        }
    }
    Ok(())
}

/// Assign consecutive identifiers to connected components by compacting the active parent table
/// in place, including the background entry.
/// Return the object count. The resulting map numbers roots by first
/// occurrence. Never use a compacted table for further scans or joins.
///
/// # Arguments
///
/// * `parents` — Mutable union-find table with entry zero reserved for background.
pub fn compact_labels<L: Label>(parents: &mut [L]) -> Result<usize> {
    if parents.is_empty()
        || parents[0].index() != 0
        || parents
            .iter()
            .enumerate()
            .skip(1)
            .any(|(i, p)| p.index() >= i)
    {
        return Err(ImageError::Layout);
    }
    L::checked(parents.len() - 1).ok_or(ImageError::Overflow)?;
    let mut count = 0;
    // Each non-root points to an earlier, already compacted entry.
    for i in 1..parents.len() {
        let p = parents[i].index();
        parents[i] = if p == 0 {
            count += 1;
            L::checked(count).ok_or(ImageError::Overflow)?
        } else {
            parents[p]
        };
    }
    Ok(count)
}

/// Replace each foreground label with its mapped identifier in place, using the same offset for
/// all supplied planes.
/// Background stays zero. Discard output on an invalid label index.
///
/// # Arguments
///
/// * `labels` — Labels to modify in place. Zero stays background.
/// * `map` — Lookup table of final labels including background.
/// * `offset` — Base added to each nonzero label before lookup.
pub fn remap_labels<L: Label>(labels: &mut [L], map: &[L], offset: usize) -> Result<()> {
    if labels.is_empty() || offset >= map.len() || map[0].index() != 0 {
        return Err(ImageError::Bounds);
    }
    // Local compaction is a direct lookup including background.
    if offset == 0 {
        for label in labels {
            *label = *map.get(label.index()).ok_or(ImageError::Bounds)?;
        }
    } else {
        let local = &map[offset..];
        for label in labels {
            let id = label.index();
            let mapped = *local.get(id).ok_or(ImageError::Bounds)?;
            *label = if id == 0 { map[0] } else { mapped };
        }
    }
    Ok(())
}
