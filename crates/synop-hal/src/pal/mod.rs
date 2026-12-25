//! Platform Abstraction Layer (`037`–`042`): OS firewall, dynamic driver loader, fork epoch, and path normalizer.

pub mod backend;
pub mod loader;
pub mod mmap;

pub use backend::{Csprng, ForkEpochStamp, HugePagePolicy, NumaNodeId, OsPal, PalError, RawLibHandle};
pub use loader::{
    DriverProbeResult, DriverProbeSpec, DynamicLib, LibrarySearchPolicy, LoaderError,
    PathNormalizer, RawSymbolPtr, SymbolResolver,
};
pub use mmap::OsMmapFile;
