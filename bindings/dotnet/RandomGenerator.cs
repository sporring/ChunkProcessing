using System;
using System.Security.Cryptography;
using System.Threading;

namespace ChunkProcessing;

/// <summary>A caller-owned simulation stream. Reuse across consecutive spans.
/// Give each worker its own generator. A fixed seed reproduces the same
/// ordered calls on a given build.</summary>
public sealed class RandomGenerator
{
    private readonly ulong seed;
    private ulong next;
    private bool exhausted;
    private int busy;

    /// <summary>Start a new simulation with an automatically chosen seed.</summary>
    public RandomGenerator()
    {
        Span<byte> bytes = stackalloc byte[sizeof(ulong)];
        RandomNumberGenerator.Fill(bytes);
        seed = BitConverter.ToUInt64(bytes);
    }

    /// <summary>Create a seeded random generator for a reproducible sequence of noise samples.</summary>
    /// <param name="seed">Seed for the ordered random sequence.</param>
    public RandomGenerator(ulong seed) => this.seed = seed;

    // Guard one synchronous native call. Never share a mutable pointer across
    // the boundary. The native kernel checks the last index before writing.
    internal readonly ref struct Draw
    {
        private readonly RandomGenerator owner;
        private readonly ulong count;

        internal Draw(RandomGenerator rng, int length, bool active)
        {
            ArgumentNullException.ThrowIfNull(rng);
            if (Interlocked.Exchange(ref rng.busy, 1) != 0)
                throw new InvalidOperationException("Use one random generator per worker.");
            owner = rng;
            count = active ? (ulong)length : 0;
            if (rng.exhausted && count != 0)
            {
                Dispose();
                throw new OverflowException("Random generator exhausted.");
            }
        }

        internal ulong Seed => owner.seed;
        internal ulong First => owner.next;

        internal void Commit()
        {
            if (count == 0) return;
            owner.next = unchecked(owner.next + count);
            owner.exhausted = owner.next == 0;
        }

        public void Dispose() => Volatile.Write(ref owner.busy, 0);
    }
}
