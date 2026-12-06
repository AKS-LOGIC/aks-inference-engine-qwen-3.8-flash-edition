//! Minimal GPU allocation ledger and contiguous L2-pinned workspace arena.
//!
//! All legacy CUDA-graph capture, replay, plan serialization, digest, and audit
//! ladders have been removed for Wave-8 single-path fused serving. Only the
//! append-only allocation ledger (`alloc_zeros`, `ledger_charge`) and the
//! 256 B-aligned `HotArena` / `DevBuf` helpers remain.

use cudarc::driver::sys;
use std::sync::Mutex;

/// One entry of the append-only allocation ledger: `(ordinal, bytes, dtype, ptr, label)`.
#[derive(Clone, Debug)]
pub struct AllocRecord {
    pub ordinal: u64,
    pub bytes: usize,
    pub dtype: String,
    pub ptr: u64,
    pub label: String,
}

static LEDGER: Mutex<Vec<AllocRecord>> = Mutex::new(Vec::new());

fn ledger_lock() -> std::sync::MutexGuard<'static, Vec<AllocRecord>> {
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

fn push_alloc(mut rec: AllocRecord) -> AllocRecord {
    let mut g = ledger_lock();
    rec.ordinal = g.len() as u64;
    g.push(rec.clone());
    rec
}

fn dtype_name<T>() -> String {
    std::any::type_name::<T>()
        .rsplit("::")
        .next()
        .unwrap_or("?")
        .to_string()
}

/// Drop-in replacement for `stream.alloc_zeros::<T>(len)` that charges the
/// append-only allocation ledger with the caller's source location.
#[track_caller]
pub fn alloc_zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    len: usize,
) -> std::result::Result<cudarc::driver::CudaSlice<T>, cudarc::driver::DriverError> {
    let s = stream.alloc_zeros::<T>(len)?;
    let ptr = {
        use cudarc::driver::DevicePtr;
        s.device_ptr(stream).0
    };
    let site = std::panic::Location::caller();
    push_alloc(AllocRecord {
        ordinal: 0,
        bytes: len * std::mem::size_of::<T>(),
        dtype: dtype_name::<T>(),
        ptr,
        label: format!("{}:{}", site.file(), site.line()),
    });
    Ok(s)
}

/// Charge an external device allocation into the append-only ledger.
pub fn ledger_charge(label: &str, ptr: u64, bytes: usize, dtype: &str) -> AllocRecord {
    push_alloc(AllocRecord {
        ordinal: 0,
        bytes,
        dtype: dtype.to_string(),
        ptr,
        label: label.to_string(),
    })
}

/// 2 x 128 B SM120 L2 cache line alignment for contiguous workspace arenas.
pub const L2_ARENA_ALIGN: usize = 256;

const _: () = assert!(L2_ARENA_ALIGN == 256 && L2_ARENA_ALIGN.is_power_of_two());

fn arena_range(bounds: impl std::ops::RangeBounds<usize>, len: usize) -> (usize, usize) {
    use std::ops::Bound;
    let start = match bounds.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s.checked_add(1).expect("ArenaSlice range start overflow"),
        Bound::Unbounded => 0,
    };
    let end = match bounds.end_bound() {
        Bound::Included(&e) => e.checked_add(1).expect("ArenaSlice range end overflow"),
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(
        start <= end && end <= len,
        "ArenaSlice range {start}..{end} out of bounds {len}"
    );
    (start, end)
}

/// Contiguous 256 B-aligned GPU workspace arena for `CUaccessPolicyWindow` L2 pinning.
/// Holds one `Arc<CudaSlice<u8>>` so `ArenaSlice<T>` handles share one virtual range
/// (`<= 24 MiB`) without double-free or VMM page-granularity inflation.
pub struct HotArena {
    backing: std::sync::Arc<cudarc::driver::CudaSlice<u8>>,
    base_ptr: u64,
    cursor: usize,
    capacity: usize,
}

pub struct ArenaSlice<T> {
    backing: std::sync::Arc<cudarc::driver::CudaSlice<u8>>,
    ptr: u64,
    len: usize,
    _marker: std::marker::PhantomData<T>,
}

pub struct ArenaView<'a, T> {
    ptr: u64,
    len: usize,
    stream: &'a std::sync::Arc<cudarc::driver::CudaStream>,
    _marker: std::marker::PhantomData<&'a [T]>,
}

pub struct ArenaViewMut<'a, T> {
    ptr: u64,
    len: usize,
    stream: &'a std::sync::Arc<cudarc::driver::CudaStream>,
    _marker: std::marker::PhantomData<&'a mut [T]>,
}

impl<T> ArenaSlice<T> {
    #[inline]
    pub fn raw_ptr(&self) -> u64 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_view(&self) -> ArenaView<'_, T> {
        ArenaView {
            ptr: self.ptr,
            len: self.len,
            stream: cudarc::driver::DeviceSlice::stream(&*self.backing),
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn as_view_mut(&mut self) -> ArenaViewMut<'_, T> {
        ArenaViewMut {
            ptr: self.ptr,
            len: self.len,
            stream: cudarc::driver::DeviceSlice::stream(&*self.backing),
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn slice(&self, bounds: impl std::ops::RangeBounds<usize>) -> ArenaView<'_, T> {
        let (start, end) = arena_range(bounds, self.len);
        ArenaView {
            ptr: self.ptr + (start * std::mem::size_of::<T>()) as u64,
            len: end - start,
            stream: cudarc::driver::DeviceSlice::stream(&*self.backing),
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn slice_mut(&mut self, bounds: impl std::ops::RangeBounds<usize>) -> ArenaViewMut<'_, T> {
        let (start, end) = arena_range(bounds, self.len);
        ArenaViewMut {
            ptr: self.ptr + (start * std::mem::size_of::<T>()) as u64,
            len: end - start,
            stream: cudarc::driver::DeviceSlice::stream(&*self.backing),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'a, T> ArenaView<'a, T> {
    #[inline]
    pub fn raw_ptr(&self) -> u64 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn slice(&self, bounds: impl std::ops::RangeBounds<usize>) -> ArenaView<'a, T> {
        let (start, end) = arena_range(bounds, self.len);
        ArenaView {
            ptr: self.ptr + (start * std::mem::size_of::<T>()) as u64,
            len: end - start,
            stream: self.stream,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'a, T> ArenaViewMut<'a, T> {
    #[inline]
    pub fn raw_ptr(&self) -> u64 {
        self.ptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for ArenaSlice<T> {
    fn len(&self) -> usize {
        self.len
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        cudarc::driver::DeviceSlice::stream(&*self.backing)
    }
}

impl<T> cudarc::driver::DevicePtr<T> for ArenaSlice<T> {
    fn device_ptr<'a>(
        &'a self,
        _stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

impl<T> cudarc::driver::DevicePtrMut<T> for ArenaSlice<T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        _stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for ArenaView<'_, T> {
    fn len(&self) -> usize {
        self.len
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        self.stream
    }
}

impl<T> cudarc::driver::DevicePtr<T> for ArenaView<'_, T> {
    fn device_ptr<'a>(
        &'a self,
        _stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for ArenaViewMut<'_, T> {
    fn len(&self) -> usize {
        self.len
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        self.stream
    }
}

impl<T> cudarc::driver::DevicePtr<T> for ArenaViewMut<'_, T> {
    fn device_ptr<'a>(
        &'a self,
        _stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

impl<T> cudarc::driver::DevicePtrMut<T> for ArenaViewMut<'_, T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        _stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        (self.ptr, cudarc::driver::SyncOnDrop::Record(None))
    }
}

unsafe impl<'a, 'b: 'a, T> cudarc::driver::PushKernelArg<&'b ArenaSlice<T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b ArenaSlice<T>) -> &mut Self {
        self.arg(&arg.ptr)
    }
}

unsafe impl<'a, 'b: 'a, T> cudarc::driver::PushKernelArg<&'b mut ArenaSlice<T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut ArenaSlice<T>) -> &mut Self {
        self.arg(&arg.ptr)
    }
}

unsafe impl<'a, 'b: 'a, 'c: 'b, T> cudarc::driver::PushKernelArg<&'b ArenaView<'c, T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b ArenaView<'c, T>) -> &mut Self {
        self.arg(&arg.ptr)
    }
}

unsafe impl<'a, 'b: 'a, 'c: 'b, T> cudarc::driver::PushKernelArg<&'b mut ArenaViewMut<'c, T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut ArenaViewMut<'c, T>) -> &mut Self {
        self.arg(&arg.ptr)
    }
}

pub enum DevBuf<T> {
    Owned(cudarc::driver::CudaSlice<T>),
    Arena(ArenaSlice<T>),
}

pub enum DevView<'a, T> {
    Owned(cudarc::driver::CudaView<'a, T>),
    Arena(ArenaView<'a, T>),
}

pub enum DevViewMut<'a, T> {
    Owned(cudarc::driver::CudaViewMut<'a, T>),
    Arena(ArenaViewMut<'a, T>),
}

impl<T> From<cudarc::driver::CudaSlice<T>> for DevBuf<T> {
    fn from(s: cudarc::driver::CudaSlice<T>) -> Self {
        Self::Owned(s)
    }
}

impl<T> From<ArenaSlice<T>> for DevBuf<T> {
    fn from(a: ArenaSlice<T>) -> Self {
        Self::Arena(a)
    }
}

impl<T> DevBuf<T> {
    #[track_caller]
    pub fn alloc_or_carve(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        hot: Option<&mut HotArena>,
        len: usize,
    ) -> std::result::Result<Self, cudarc::driver::DriverError>
    where
        T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
    {
        match hot {
            Some(arena) => Ok(Self::Arena(arena.carve::<T>(len))),
            None => Ok(Self::Owned(alloc_zeros::<T>(stream, len)?)),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(s) => s.len(),
            Self::Arena(a) => a.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn raw_ptr(&self, stream: &cudarc::driver::CudaStream) -> u64 {
        use cudarc::driver::DevicePtr;
        match self {
            Self::Owned(s) => s.device_ptr(stream).0,
            Self::Arena(a) => a.raw_ptr(),
        }
    }

    #[inline]
    pub fn as_view(&self) -> DevView<'_, T> {
        match self {
            Self::Owned(s) => DevView::Owned(s.as_view()),
            Self::Arena(a) => DevView::Arena(a.as_view()),
        }
    }

    #[inline]
    pub fn as_view_mut(&mut self) -> DevViewMut<'_, T> {
        match self {
            Self::Owned(s) => DevViewMut::Owned(s.as_view_mut()),
            Self::Arena(a) => DevViewMut::Arena(a.as_view_mut()),
        }
    }

    #[inline]
    pub fn slice(&self, bounds: impl std::ops::RangeBounds<usize>) -> DevView<'_, T> {
        match self {
            Self::Owned(s) => DevView::Owned(s.slice(bounds)),
            Self::Arena(a) => DevView::Arena(a.slice(bounds)),
        }
    }

    #[inline]
    pub fn slice_mut(&mut self, bounds: impl std::ops::RangeBounds<usize>) -> DevViewMut<'_, T> {
        match self {
            Self::Owned(s) => DevViewMut::Owned(s.slice_mut(bounds)),
            Self::Arena(a) => DevViewMut::Arena(a.slice_mut(bounds)),
        }
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for DevBuf<T> {
    fn len(&self) -> usize {
        DevBuf::len(self)
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        match self {
            Self::Owned(s) => cudarc::driver::DeviceSlice::stream(s),
            Self::Arena(a) => cudarc::driver::DeviceSlice::stream(a),
        }
    }
}

impl<T> cudarc::driver::DevicePtr<T> for DevBuf<T> {
    fn device_ptr<'a>(
        &'a self,
        stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        match self {
            Self::Owned(s) => s.device_ptr(stream),
            Self::Arena(a) => a.device_ptr(stream),
        }
    }
}

impl<T> cudarc::driver::DevicePtrMut<T> for DevBuf<T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        match self {
            Self::Owned(s) => s.device_ptr_mut(stream),
            Self::Arena(a) => a.device_ptr_mut(stream),
        }
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for DevView<'_, T> {
    fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Arena(v) => v.len(),
        }
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        match self {
            Self::Owned(v) => cudarc::driver::DeviceSlice::stream(v),
            Self::Arena(v) => cudarc::driver::DeviceSlice::stream(v),
        }
    }
}

impl<T> cudarc::driver::DevicePtr<T> for DevView<'_, T> {
    fn device_ptr<'a>(
        &'a self,
        stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        match self {
            Self::Owned(v) => v.device_ptr(stream),
            Self::Arena(v) => v.device_ptr(stream),
        }
    }
}

impl<T> cudarc::driver::DeviceSlice<T> for DevViewMut<'_, T> {
    fn len(&self) -> usize {
        match self {
            Self::Owned(v) => cudarc::driver::DeviceSlice::len(v),
            Self::Arena(v) => v.len(),
        }
    }

    fn stream(&self) -> &std::sync::Arc<cudarc::driver::CudaStream> {
        match self {
            Self::Owned(v) => cudarc::driver::DeviceSlice::stream(v),
            Self::Arena(v) => cudarc::driver::DeviceSlice::stream(v),
        }
    }
}

impl<T> cudarc::driver::DevicePtr<T> for DevViewMut<'_, T> {
    fn device_ptr<'a>(
        &'a self,
        stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        match self {
            Self::Owned(v) => v.device_ptr(stream),
            Self::Arena(v) => v.device_ptr(stream),
        }
    }
}

impl<T> cudarc::driver::DevicePtrMut<T> for DevViewMut<'_, T> {
    fn device_ptr_mut<'a>(
        &'a mut self,
        stream: &'a cudarc::driver::CudaStream,
    ) -> (sys::CUdeviceptr, cudarc::driver::SyncOnDrop<'a>) {
        match self {
            Self::Owned(v) => v.device_ptr_mut(stream),
            Self::Arena(v) => v.device_ptr_mut(stream),
        }
    }
}

unsafe impl<'a, 'b: 'a, T> cudarc::driver::PushKernelArg<&'b DevBuf<T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b DevBuf<T>) -> &mut Self {
        match arg {
            DevBuf::Owned(s) => self.arg(s),
            DevBuf::Arena(a) => self.arg(&a.ptr),
        }
    }
}

unsafe impl<'a, 'b: 'a, T> cudarc::driver::PushKernelArg<&'b mut DevBuf<T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut DevBuf<T>) -> &mut Self {
        match arg {
            DevBuf::Owned(s) => self.arg(s),
            DevBuf::Arena(a) => self.arg(&a.ptr),
        }
    }
}

unsafe impl<'a, 'b: 'a, 'c: 'b, T> cudarc::driver::PushKernelArg<&'b DevView<'c, T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b DevView<'c, T>) -> &mut Self {
        match arg {
            DevView::Owned(v) => self.arg(v),
            DevView::Arena(v) => self.arg(&v.ptr),
        }
    }
}

unsafe impl<'a, 'b: 'a, 'c: 'b, T> cudarc::driver::PushKernelArg<&'b mut DevViewMut<'c, T>>
    for cudarc::driver::LaunchArgs<'a>
{
    #[inline(always)]
    fn arg(&mut self, arg: &'b mut DevViewMut<'c, T>) -> &mut Self {
        match arg {
            DevViewMut::Owned(v) => self.arg(v),
            DevViewMut::Arena(v) => self.arg(&v.ptr),
        }
    }
}

impl HotArena {
    pub fn new(
        stream: &std::sync::Arc<cudarc::driver::CudaStream>,
        capacity_bytes: usize,
        label: &str,
    ) -> std::result::Result<Self, cudarc::driver::DriverError> {
        let aligned_cap = (capacity_bytes + L2_ARENA_ALIGN - 1) & !(L2_ARENA_ALIGN - 1);
        let backing = std::sync::Arc::new(stream.alloc_zeros::<u8>(aligned_cap)?);
        let base_ptr = {
            use cudarc::driver::DevicePtr;
            backing.device_ptr(stream).0
        };
        debug_assert_eq!(base_ptr % (L2_ARENA_ALIGN as u64), 0);
        let _ = ledger_charge(label, base_ptr, aligned_cap, "HotArena<u8>");
        Ok(Self {
            backing,
            base_ptr,
            cursor: 0,
            capacity: aligned_cap,
        })
    }

    #[track_caller]
    pub fn carve<T>(&mut self, len: usize) -> ArenaSlice<T> {
        let elem_bytes = std::mem::size_of::<T>();
        let bytes = len.checked_mul(elem_bytes).expect("HotArena byte overflow");
        let off = (self.cursor + L2_ARENA_ALIGN - 1) & !(L2_ARENA_ALIGN - 1);
        let end = off.checked_add(bytes).expect("HotArena offset overflow");
        assert!(
            end <= self.capacity,
            "HotArena exhausted: need {end} B, capacity {} B",
            self.capacity
        );
        self.cursor = end;
        let ptr = self.base_ptr + off as u64;
        let site = std::panic::Location::caller();
        let _ = ledger_charge(
            &format!("arena@{}:{}", site.file(), site.line()),
            ptr,
            bytes,
            &dtype_name::<T>(),
        );
        ArenaSlice {
            backing: std::sync::Arc::clone(&self.backing),
            ptr,
            len,
            _marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn base_ptr(&self) -> u64 {
        self.base_ptr
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }
}
