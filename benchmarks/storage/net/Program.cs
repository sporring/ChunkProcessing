using System.Buffers;
using System.Buffers.Binary;
using System.Diagnostics;
using BitMiracle.LibTiff.Classic;
using ZarrNET.Core.Zarr;
using ZarrNET.Core.Zarr.Store;

var root = args[0];
bool zarr = args[1] == "zarr";
bool deflate = args[2] == "deflate";
var dims = args.Skip(3).Select(int.Parse).ToArray();
int d = dims[0], h = dims[1], w = dims[2], bz = dims[3], by = dims[4], bx = dims[5];
var expected = File.ReadAllBytes(Path.Combine(root, "block.bin"));
int n = checked(bz * by * bx * 2);
if (expected.Length != n || n < 8) throw new InvalidDataException();
var buf = ArrayPool<byte>.Shared.Rent(n);
try
{
    var active = buf.AsMemory(0, n);
    expected.CopyTo(active);
    foreach (string op in new[] {"read", "write", "copy", "verify"})
    for (int trial = 0; trial < (op == "verify" ? 1 : dims[6]); ++trial)
    {
        bool reading = op != "write", writing = op is "write" or "copy";
        long allocated = GC.GetTotalAllocatedBytes(true);
        var timer = Stopwatch.StartNew();
        var src = Path.Combine(root, "src");
        var dst = Path.Combine(root, op + trial);
        int i = 0;
        using (var input = zarr && reading ? new LocalFileSystemStore(src) : null)
        using (var output = zarr && writing ? new LocalFileSystemStore(dst) : null)
        {
            var a = input == null ? null : await Open(input, src);
            var b = output == null ? null : await Open(output, dst);
            long[] key = new long[5];
            for (int z = 0; z < d/bz; ++z)
            for (int y = 0; y < h/by; ++y)
            for (int x = 0; x < w/bx; ++x)
            {
                key[2] = z; key[3] = y; key[4] = x;
                ++i;
                if (!reading) BinaryPrimitives.WriteInt64LittleEndian(active.Span, i);
                else if (zarr) await a.ReadChunkDecodedAsync(key, active, true);
                else Page(Path.Combine(src, z+".tif"), false);
                if (writing)
                {
                    if (zarr) await b.WriteChunkDecodedAsync(key, active, true);
                    else Page(Path.Combine(dst, z+".tif"), true);
                }
                if (op == "verify") Verify(i);
            }
        }
        timer.Stop();
        allocated = GC.GetTotalAllocatedBytes(true) - allocated;
        Verify(i);
        if (op != "verify")
            Console.WriteLine($"{op} {trial} {(long)timer.Elapsed.TotalNanoseconds} {allocated}");
    }
}
finally { ArrayPool<byte>.Shared.Return(buf); }

static async Task<ZarrArray> Open(LocalFileSystemStore store, string path)
{
    int bufferSize = int.Parse(Environment.GetEnvironmentVariable("CP_NET_BUFFER") ?? "0");
    IZarrStore selected = bufferSize > 0
        ? new DirectStore(path, store, bufferSize) : store;
    var group = await ZarrGroup.OpenRootAsync(selected);
    return await group.OpenArrayAsync("0");
}

void Verify(int i)
{
    BinaryPrimitives.WriteInt64LittleEndian(expected, i);
    if (!buf.AsSpan(0, n).SequenceEqual(expected)) throw new InvalidDataException($"Block {i}");
}

void Page(string file, bool write)
{
    using var t = Tiff.Open(file, write ? "w" : "rc") ?? throw new IOException(file);
    if (write)
    {
        t.SetField(TiffTag.IMAGEWIDTH, w);
        t.SetField(TiffTag.IMAGELENGTH, h);
        t.SetField(TiffTag.BITSPERSAMPLE, 16);
        t.SetField(TiffTag.SAMPLESPERPIXEL, 1);
        t.SetField(TiffTag.ROWSPERSTRIP, h);
        t.SetField(TiffTag.PHOTOMETRIC, Photometric.MINISBLACK);
        t.SetField(TiffTag.PLANARCONFIG, PlanarConfig.CONTIG);
        t.SetField(TiffTag.COMPRESSION, deflate ? Compression.ADOBE_DEFLATE : Compression.NONE);
        if (deflate) t.SetField(TiffTag.ZIPQUALITY, 6);
        if (t.WriteEncodedStrip(0, buf, n) < 0 || !t.WriteDirectory()) throw new IOException(file);
    }
    else if (t.ReadEncodedStrip(0, buf, 0, n) != n) throw new IOException(file);
}

// Diagnostic for generated local fixtures only. Leave array and codec logic
// unchanged. Vary FileStream buffering while holding all other store code fixed.
sealed class DirectStore(string root, LocalFileSystemStore inner, int bufferSize) : IZarrStore
{
    public Task<byte[]> ReadAsync(string key, CancellationToken ct = default)
        => inner.ReadAsync(key, ct);
    public Task<bool> ExistsAsync(string key, CancellationToken ct = default)
        => inner.ExistsAsync(key, ct);
    public Task<IReadOnlyList<string>> ListAsync(string prefix = "", CancellationToken ct = default)
        => inner.ListAsync(prefix, ct);
    public Task DeleteAsync(string key, CancellationToken ct = default)
        => throw new NotSupportedException();
    public ValueTask DisposeAsync() => ValueTask.CompletedTask; // owner disposes inner
    public Task WriteAsync(string key, byte[] bytes, CancellationToken ct = default)
        => WriteAsync(key, bytes.AsMemory(), ct);

    private string Local(string key)
    {
        if (key.Contains("..") || Path.IsPathRooted(key)) throw new ArgumentException(nameof(key));
        return Path.Combine(root, key);
    }

    public async Task<int?> ReadAsync(string key, Memory<byte> dst, CancellationToken ct = default)
    {
        string path = Local(key);
        if (!File.Exists(path)) return null;
        int n = checked((int)new FileInfo(path).Length);
        await using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize, FileOptions.Asynchronous | FileOptions.SequentialScan);
        await stream.ReadExactlyAsync(dst[..n], ct);
        return n;
    }

    public async Task WriteAsync(string key, ReadOnlyMemory<byte> data, CancellationToken ct = default)
    {
        string path = Local(key);
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        await using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None,
            bufferSize, FileOptions.Asynchronous | FileOptions.SequentialScan);
        await stream.WriteAsync(data, ct);
    }
}
