# Checking the upstream implementations

Run the commands below from the ChunkProcessing root. Neither upstream implementation is included. Each check reads the same hand-reviewed fixture and exits with an error on disagreement. Neither command changes the expected results.

## StackProcessing

Use a separate trusted checkout of [StackProcessing at 291d7e5](https://github.com/sporring/stackProcessing/tree/291d7e53f7540de3c8618dc178d4aeae9e080af4) and the .NET 10 SDK. If you already have this revision, only the last command is needed. To preserve your current working branch, create a detached worktree from a sibling checkout.

```sh
git -C ../stackProcessing worktree add --detach ../stackProcessing-baseline 291d7e53f7540de3c8618dc178d4aeae9e080af4
dotnet fsi --lib:../stackProcessing-baseline/src/Chunk --exec reference/stackprocessing/check.fsx
```

The F# script loads the two files compiled by [Chunk.Core.fsproj](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/Chunk.Core.fsproj). It invokes [thresholdToUInt8Chunk](https://github.com/sporring/stackProcessing/blob/291d7e53f7540de3c8618dc178d4aeae9e080af4/src/Chunk/ChunkFunctions.fs#L2177) directly. This checks the numerical kernel, active buffer length and shape. It leaves pipeline metadata, reference counting across stages and asynchronous behavior for tests in StackProcessing. This particular kernel does not call the native lowlevel library.

If the image project has since moved, add a new reference driver and record the new revision. Keep the existing fixture until any behavioral difference has been reviewed.

## qim3d

Use a Python 3.12 environment with [qim3d 1.7.0](https://pypi.org/project/qim3d/1.7.0/) and its filter dependencies. Run this in the existing qim3d environment or a dedicated virtual environment.

```sh
python reference/qim3d/check.py
```

This checks the public callable, including dtype, shape, sample values and input immutability. It does not import the new Rust code. When native dispatch is introduced, retain this separately pinned environment for reference runs.

## Updating expectations

Keep one reviewed case per behavior. Record the new reference revision, the observed difference and the reason for accepting it in the same change. A new Rust result on its own is insufficient evidence to change a reference value.
