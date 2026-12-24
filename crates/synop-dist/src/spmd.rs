//! Multi-Node SPMD Bootstrap & Rendezvous (`SpmdEnv`, `TcpStore`)
//!
//! Enables real multi-process / multi-node distributed execution over standard `torchrun` or SLURM
//! environment variables without any external networking crate dependency:
//! - [`SpmdEnv`]: Parses `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`
//!   (falling back to `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`).
//! - [`TcpStore`]: Lightweight pure-Rust TCP key-value rendezvous store supporting `set`, blocking
//!   `get` (with timeout), atomic `add`, global `barrier`, and 128-byte [`NcclUniqueId`] exchange
//!   for multi-node `ncclCommInitRank`.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use synop_compute::{ComputeError, ComputeResult};

use crate::nccl_sys::NcclUniqueId;

/// Parsed multi-process / multi-node SPMD launcher environment (`torchrun` or SLURM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpmdEnv {
    pub rank: usize,
    pub local_rank: usize,
    pub world_size: usize,
    pub master_addr: String,
    pub master_port: u16,
}

impl SpmdEnv {
    /// Parses SPMD launcher variables from the current process environment.
    pub fn from_env() -> ComputeResult<Self> {
        let rank = read_usize_env(&["RANK", "SLURM_PROCID"]).unwrap_or(0);
        let local_rank = read_usize_env(&["LOCAL_RANK", "SLURM_LOCALID"]).unwrap_or(rank);
        let world_size = read_usize_env(&["WORLD_SIZE", "SLURM_NTASKS"]).unwrap_or(1);
        if world_size == 0 || rank >= world_size {
            return Err(ComputeError::InvalidArgument(
                "SpmdEnv requires 0 <= rank < world_size",
            ));
        }
        let master_addr = std::env::var("MASTER_ADDR").unwrap_or_else(|_| "127.0.0.1".to_string());
        let master_port = std::env::var("MASTER_PORT")
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .unwrap_or(29500);
        Ok(Self {
            rank,
            local_rank,
            world_size,
            master_addr,
            master_port,
        })
    }

    pub fn is_master(&self) -> bool {
        self.rank == 0
    }

    pub fn master_socket_addr(&self) -> String {
        format!("{}:{}", self.master_addr, self.master_port)
    }
}

fn read_usize_env(keys: &[&str]) -> Option<usize> {
    for k in keys {
        if let Ok(v) = std::env::var(k) {
            if let Ok(parsed) = v.trim().parse::<usize>() {
                return Some(parsed);
            }
        }
    }
    None
}

// ============================================================================
// Pure-Rust TCP Rendezvous Store (`TcpStore`)
// ============================================================================

const OP_SET: u8 = 1;
const OP_GET: u8 = 2;
const OP_ADD: u8 = 3;

const RESP_OK: u8 = 0;
const RESP_ERR: u8 = 1;

struct StoreState {
    kv: HashMap<String, Vec<u8>>,
    counters: HashMap<String, i64>,
}

/// Embedded TCP rendezvous server (typically started on `rank == 0`).
pub struct TcpStoreServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl TcpStoreServer {
    /// Binds a TCP rendezvous server on `bind_addr` (pass `"127.0.0.1:0"` for an ephemeral port).
    pub fn bind(bind_addr: &str) -> Result<Self, String> {
        let listener =
            TcpListener::bind(bind_addr).map_err(|e| format!("TcpStore bind failed: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("TcpStore local_addr failed: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("TcpStore set_nonblocking failed: {e}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let shared = Arc::new((
            Mutex::new(StoreState {
                kv: HashMap::new(),
                counters: HashMap::new(),
            }),
            Condvar::new(),
        ));

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let st = Arc::clone(&shared);
                        thread::spawn(move || {
                            let _ = handle_client(stream, st);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(2));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            addr,
            stop,
            handle: Some(handle),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for TcpStoreServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake up accept loop cleanly if needed.
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn handle_client(
    mut stream: TcpStream,
    shared: Arc<(Mutex<StoreState>, Condvar)>,
) -> std::io::Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    let mut op = [0u8; 1];
    stream.read_exact(&mut op)?;
    let mut klen_buf = [0u8; 4];
    stream.read_exact(&mut klen_buf)?;
    let klen = u32::from_le_bytes(klen_buf) as usize;
    let mut kbuf = vec![0u8; klen];
    stream.read_exact(&mut kbuf)?;
    let key = String::from_utf8_lossy(&kbuf).into_owned();

    match op[0] {
        OP_SET => {
            let mut vlen_buf = [0u8; 4];
            stream.read_exact(&mut vlen_buf)?;
            let vlen = u32::from_le_bytes(vlen_buf) as usize;
            let mut vbuf = vec![0u8; vlen];
            stream.read_exact(&mut vbuf)?;
            let (lock, cvar) = &*shared;
            let mut guard = lock.lock().unwrap();
            guard.kv.insert(key, vbuf);
            cvar.notify_all();
            drop(guard);
            stream.write_all(&[RESP_OK, 0, 0, 0, 0])?;
        }
        OP_GET => {
            let mut to_buf = [0u8; 8];
            stream.read_exact(&mut to_buf)?;
            let timeout_ms = u64::from_le_bytes(to_buf);
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            let (lock, cvar) = &*shared;
            let mut guard = lock.lock().unwrap();
            let val = loop {
                if let Some(v) = guard.kv.get(&key) {
                    break Some(v.clone());
                }
                let now = Instant::now();
                if now >= deadline {
                    break None;
                }
                let (g, _) = cvar.wait_timeout(guard, deadline - now).unwrap();
                guard = g;
            };
            drop(guard);
            if let Some(v) = val {
                stream.write_all(&[RESP_OK])?;
                stream.write_all(&(v.len() as u32).to_le_bytes())?;
                stream.write_all(&v)?;
            } else {
                stream.write_all(&[RESP_ERR, 0, 0, 0, 0])?;
            }
        }
        OP_ADD => {
            let mut delta_buf = [0u8; 8];
            stream.read_exact(&mut delta_buf)?;
            let delta = i64::from_le_bytes(delta_buf);
            let (lock, cvar) = &*shared;
            let mut guard = lock.lock().unwrap();
            let entry = guard.counters.entry(key).or_insert(0);
            *entry += delta;
            let cur = *entry;
            cvar.notify_all();
            drop(guard);
            stream.write_all(&[RESP_OK])?;
            stream.write_all(&8u32.to_le_bytes())?;
            stream.write_all(&cur.to_le_bytes())?;
        }
        _ => {
            stream.write_all(&[RESP_ERR, 0, 0, 0, 0])?;
        }
    }
    Ok(())
}

/// Client handle to a [`TcpStoreServer`] used by every SPMD rank to exchange metadata & synchronize.
#[derive(Debug, Clone)]
pub struct TcpStoreClient {
    addr: String,
    default_timeout: Duration,
}

impl TcpStoreClient {
    pub fn new(addr: impl Into<String>, default_timeout: Duration) -> Self {
        Self {
            addr: addr.into(),
            default_timeout,
        }
    }

    fn connect_with_retry(&self, timeout: Duration) -> Result<TcpStream, String> {
        let deadline = Instant::now() + timeout;
        loop {
            match TcpStream::connect(&self.addr) {
                Ok(s) => {
                    let _ = s.set_nodelay(true);
                    return Ok(s);
                }
                Err(e) => {
                    if Instant::now() >= deadline {
                        return Err(format!("TcpStoreClient connect({}) failed: {e}", self.addr));
                    }
                    thread::sleep(Duration::from_millis(15));
                }
            }
        }
    }

    pub fn set(&self, key: &str, value: &[u8]) -> Result<(), String> {
        let mut s = self.connect_with_retry(self.default_timeout)?;
        let kb = key.as_bytes();
        s.write_all(&[OP_SET])
            .and_then(|_| s.write_all(&(kb.len() as u32).to_le_bytes()))
            .and_then(|_| s.write_all(kb))
            .and_then(|_| s.write_all(&(value.len() as u32).to_le_bytes()))
            .and_then(|_| s.write_all(value))
            .map_err(|e| format!("TcpStoreClient set write failed: {e}"))?;
        let mut hdr = [0u8; 5];
        s.read_exact(&mut hdr)
            .map_err(|e| format!("TcpStoreClient set read failed: {e}"))?;
        if hdr[0] != RESP_OK {
            return Err("TcpStoreClient set returned error".to_string());
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Result<Vec<u8>, String> {
        self.get_with_timeout(key, self.default_timeout)
    }

    pub fn get_with_timeout(&self, key: &str, timeout: Duration) -> Result<Vec<u8>, String> {
        let mut s = self.connect_with_retry(timeout)?;
        let kb = key.as_bytes();
        let ms = timeout.as_millis().min(u64::MAX as u128) as u64;
        s.write_all(&[OP_GET])
            .and_then(|_| s.write_all(&(kb.len() as u32).to_le_bytes()))
            .and_then(|_| s.write_all(kb))
            .and_then(|_| s.write_all(&ms.to_le_bytes()))
            .map_err(|e| format!("TcpStoreClient get write failed: {e}"))?;
        let mut hdr = [0u8; 5];
        s.read_exact(&mut hdr)
            .map_err(|e| format!("TcpStoreClient get read failed: {e}"))?;
        if hdr[0] != RESP_OK {
            return Err(format!("TcpStoreClient get timed out for key '{key}'"));
        }
        let vlen = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
        let mut vbuf = vec![0u8; vlen];
        s.read_exact(&mut vbuf)
            .map_err(|e| format!("TcpStoreClient get payload read failed: {e}"))?;
        Ok(vbuf)
    }

    pub fn add(&self, key: &str, delta: i64) -> Result<i64, String> {
        let mut s = self.connect_with_retry(self.default_timeout)?;
        let kb = key.as_bytes();
        s.write_all(&[OP_ADD])
            .and_then(|_| s.write_all(&(kb.len() as u32).to_le_bytes()))
            .and_then(|_| s.write_all(kb))
            .and_then(|_| s.write_all(&delta.to_le_bytes()))
            .map_err(|e| format!("TcpStoreClient add write failed: {e}"))?;
        let mut hdr = [0u8; 5];
        s.read_exact(&mut hdr)
            .map_err(|e| format!("TcpStoreClient add read failed: {e}"))?;
        if hdr[0] != RESP_OK {
            return Err("TcpStoreClient add failed".to_string());
        }
        let mut vbuf = [0u8; 8];
        s.read_exact(&mut vbuf)
            .map_err(|e| format!("TcpStoreClient add payload read failed: {e}"))?;
        Ok(i64::from_le_bytes(vbuf))
    }

    /// Global barrier across `world_size` SPMD processes using atomic counter + release key.
    pub fn barrier(&self, tag: &str, world_size: usize) -> Result<(), String> {
        let count_key = format!("__barrier_cnt/{tag}");
        let done_key = format!("__barrier_done/{tag}");
        let arrived = self.add(&count_key, 1)?;
        if arrived as usize >= world_size {
            self.set(&done_key, b"1")?;
        } else {
            let _ = self.get(&done_key)?;
        }
        Ok(())
    }

    /// Broadcasts rank 0's 128-byte [`NcclUniqueId`] to all ranks in a multi-node communicator group.
    pub fn exchange_nccl_unique_id(
        &self,
        group_name: &str,
        rank: usize,
        root_unique_id: Option<NcclUniqueId>,
    ) -> Result<NcclUniqueId, String> {
        let key = format!("__nccl_uid/{group_name}");
        if rank == 0 {
            let uid = root_unique_id
                .ok_or_else(|| "rank 0 must supply NcclUniqueId to exchange".to_string())?;
            let bytes: Vec<u8> = uid.internal.iter().map(|&c| c as u8).collect();
            self.set(&key, &bytes)?;
            Ok(uid)
        } else {
            let bytes = self.get(&key)?;
            if bytes.len() != 128 {
                return Err(format!(
                    "expected 128-byte NcclUniqueId, got {} bytes",
                    bytes.len()
                ));
            }
            let mut uid = NcclUniqueId::default();
            for (dst, &src) in uid.internal.iter_mut().zip(bytes.iter()) {
                *dst = src as core::ffi::c_char;
            }
            Ok(uid)
        }
    }
}
