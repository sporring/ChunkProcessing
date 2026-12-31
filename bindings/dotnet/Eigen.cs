using System;
using System.Runtime.InteropServices;
using R = System.ReadOnlySpan<float>;
using W = System.Span<float>;

namespace ChunkProcessing;

public static unsafe partial class Native
{
    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_symmetric_eigenvalues3_f32(float** src, float** dst, ulong n);

    /// <summary>Write the three descending algebraic eigenvalues.
    /// Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans.
    /// Nonfinite input yields NaN for that sample. Writable spans must be disjoint.</summary>
    /// <param name="xx">Borrowed XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Borrowed XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Borrowed XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Borrowed YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Borrowed YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Borrowed ZZ component, one entry per symmetric matrix.</param>
    /// <param name="e0">Writable largest eigenvalue of each matrix.</param>
    /// <param name="e1">Writable middle eigenvalue of each matrix.</param>
    /// <param name="e2">Writable smallest eigenvalue of each matrix.</param>
    public static void SymmetricEigenvalues3Into(R xx, R xy, R xz, R yy, R yz, R zz,
        W e0, W e1, W e2)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        int n = xx.Length;
        if (xy.Length != n || xz.Length != n || yy.Length != n || yz.Length != n ||
            zz.Length != n || e0.Length != n || e1.Length != n || e2.Length != n)
            throw new ArgumentException("Expected equal active component lengths.");
        fixed (float* pxx = xx, pxy = xy, pxz = xz)
        fixed (float* pyy = yy, pyz = yz, pzz = zz)
        fixed (float* pe0 = e0, pe1 = e1, pe2 = e2)
        {
            float** src = stackalloc float*[6] { pxx, pxy, pxz, pyy, pyz, pzz };
            float** dst = stackalloc float*[3] { pe0, pe1, pe2 };
            Check(cp_v1_symmetric_eigenvalues3_f32(src, dst, (ulong)n));
        }
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_symmetric_eigenvector3_f32(float** src, float** dst, ulong n, int index);

    /// <summary>Write the unit XYZ vector at eigenIndex (0 largest through 2 smallest).
    /// Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans.
    /// Nonfinite input yields NaN for that sample. Writable spans must be disjoint.</summary>
    /// <param name="xx">Borrowed XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Borrowed XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Borrowed XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Borrowed YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Borrowed YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Borrowed ZZ component, one entry per symmetric matrix.</param>
    /// <param name="eigenIndex">Zero-based direction in descending algebraic eigenvalue order, from 0 to 2.</param>
    /// <param name="x">Writable X component of the requested unit eigenvector.</param>
    /// <param name="y">Writable Y component of the requested unit eigenvector.</param>
    /// <param name="z">Writable Z component of the requested unit eigenvector.</param>
    public static void SymmetricEigenvector3Into(R xx, R xy, R xz, R yy, R yz, R zz,
        int eigenIndex, W x, W y, W z)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        int n = xx.Length;
        if (xy.Length != n || xz.Length != n || yy.Length != n || yz.Length != n ||
            zz.Length != n || x.Length != n || y.Length != n || z.Length != n)
            throw new ArgumentException("Expected equal active component lengths.");
        fixed (float* pxx = xx, pxy = xy, pxz = xz)
        fixed (float* pyy = yy, pyz = yz, pzz = zz)
        fixed (float* px = x, py = y, pz = z)
        {
            float** src = stackalloc float*[6] { pxx, pxy, pxz, pyy, pyz, pzz };
            float** dst = stackalloc float*[3] { px, py, pz };
            Check(cp_v1_symmetric_eigenvector3_f32(src, dst, (ulong)n, eigenIndex));
        }
    }

    [DllImport(Library, CallingConvention = CallingConvention.Cdecl)]
    private static extern int cp_v1_symmetric_eigensystem3_f32(float** src, float** dst, ulong n);

    /// <summary>Write descending eigenvalues followed by their three unit XYZ vectors.
    /// Supply XX, XY, XZ, YY, YZ, ZZ as separate equal-length spans.
    /// Nonfinite input yields NaN for that sample. Writable spans must be disjoint.</summary>
    /// <param name="xx">Borrowed XX component, one entry per symmetric matrix.</param>
    /// <param name="xy">Borrowed XY component, one entry per symmetric matrix.</param>
    /// <param name="xz">Borrowed XZ component, one entry per symmetric matrix.</param>
    /// <param name="yy">Borrowed YY component, one entry per symmetric matrix.</param>
    /// <param name="yz">Borrowed YZ component, one entry per symmetric matrix.</param>
    /// <param name="zz">Borrowed ZZ component, one entry per symmetric matrix.</param>
    /// <param name="e0">Writable largest eigenvalue of each matrix.</param>
    /// <param name="e1">Writable middle eigenvalue of each matrix.</param>
    /// <param name="e2">Writable smallest eigenvalue of each matrix.</param>
    /// <param name="x0">Writable X component of the unit eigenvector for e0.</param>
    /// <param name="y0">Writable Y component of the unit eigenvector for e0.</param>
    /// <param name="z0">Writable Z component of the unit eigenvector for e0.</param>
    /// <param name="x1">Writable X component of the unit eigenvector for e1.</param>
    /// <param name="y1">Writable Y component of the unit eigenvector for e1.</param>
    /// <param name="z1">Writable Z component of the unit eigenvector for e1.</param>
    /// <param name="x2">Writable X component of the unit eigenvector for e2.</param>
    /// <param name="y2">Writable Y component of the unit eigenvector for e2.</param>
    /// <param name="z2">Writable Z component of the unit eigenvector for e2.</param>
    public static void SymmetricEigensystem3Into(R xx, R xy, R xz, R yy, R yz, R zz,
        W e0, W e1, W e2, W x0, W y0, W z0,
        W x1, W y1, W z1, W x2, W y2, W z2)
    {
        if (!IsAvailable) throw new PlatformNotSupportedException();
        int n = xx.Length;
        if (xy.Length != n || xz.Length != n || yy.Length != n || yz.Length != n ||
            zz.Length != n || e0.Length != n || e1.Length != n || e2.Length != n ||
            x0.Length != n || y0.Length != n || z0.Length != n || x1.Length != n ||
            y1.Length != n || z1.Length != n || x2.Length != n || y2.Length != n ||
            z2.Length != n)
            throw new ArgumentException("Expected equal active component lengths.");
        fixed (float* pxx = xx, pxy = xy, pxz = xz)
        fixed (float* pyy = yy, pyz = yz, pzz = zz)
        fixed (float* pe0 = e0, pe1 = e1, pe2 = e2)
        fixed (float* px0 = x0, py0 = y0, pz0 = z0)
        fixed (float* px1 = x1, py1 = y1, pz1 = z1)
        fixed (float* px2 = x2, py2 = y2, pz2 = z2)
        {
            float** src = stackalloc float*[6] { pxx, pxy, pxz, pyy, pyz, pzz };
            float** dst = stackalloc float*[12] { pe0, pe1, pe2, px0, py0, pz0, px1, py1, pz1, px2, py2, pz2 };
            Check(cp_v1_symmetric_eigensystem3_f32(src, dst, (ulong)n));
        }
    }
}
