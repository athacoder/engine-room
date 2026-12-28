//! The graphics card, reached through two libraries that are already on the machine: the driver
//! (`nvcuda.dll`) and NVIDIA's run-time compiler (`nvrtc`). No CUDA toolkit is installed or needed.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::ptr::null_mut;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Ptr = *mut c_void;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> Ptr;
    fn GetProcAddress(library: Ptr, name: *const c_char) -> Ptr;
}

macro_rules! api {
    ($name:ident { $($field:ident = $symbol:literal ($($t:ty),*);)* }) => {
        struct $name { $($field: extern "system" fn($($t),*) -> i32),* }
        impl $name {
            fn load(path: &str) -> Result<Self, String> {
                let library = open(path)?;
                Ok(Self { $($field: unsafe {
                    let p = GetProcAddress(library, concat!($symbol, "\0").as_ptr().cast());
                    if p.is_null() { return Err(format!("{} is missing from {path}", $symbol)); }
                    std::mem::transmute::<Ptr, extern "system" fn($($t),*) -> i32>(p)
                }),* })
            }
        }
    };
}

fn open(path: &str) -> Result<Ptr, String> {
    let c = CString::new(path).unwrap();
    let h = unsafe { LoadLibraryA(c.as_ptr()) };
    if h.is_null() { Err(format!("could not load {path}")) } else { Ok(h) }
}

api!(Driver {
    init = "cuInit"(u32);
    device = "cuDeviceGet"(*mut i32, i32);
    device_name = "cuDeviceGetName"(*mut c_char, i32, i32);
    context = "cuCtxCreate_v2"(*mut Ptr, u32, i32);
    context_destroy = "cuCtxDestroy_v2"(Ptr);
    context_use = "cuCtxSetCurrent"(Ptr);
    module = "cuModuleLoadData"(*mut Ptr, *const u8);
    function = "cuModuleGetFunction"(*mut Ptr, Ptr, *const c_char);
    alloc = "cuMemAlloc_v2"(*mut u64, usize);
    free = "cuMemFree_v2"(u64);
    upload = "cuMemcpyHtoD_v2"(u64, *const u8, usize);
    download = "cuMemcpyDtoH_v2"(*mut u8, u64, usize);
    fill = "cuMemsetD8_v2"(u64, u8, usize);
    info = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    launch = "cuLaunchKernel"(Ptr, u32, u32, u32, u32, u32, u32, u32, Ptr, *mut Ptr, *mut Ptr);
    wait = "cuCtxSynchronize"();
    stream = "cuStreamCreate"(*mut Ptr, u32);
    record = "cuStreamBeginCapture_v2"(Ptr, u32);
    recorded = "cuStreamEndCapture"(Ptr, *mut Ptr);
    prepare = "cuGraphInstantiateWithFlags"(*mut Ptr, Ptr, u64);
    play = "cuGraphLaunch"(Ptr, Ptr);
    forget_plan = "cuGraphDestroy"(Ptr);
    forget_graph = "cuGraphExecDestroy"(Ptr);
});

api!(Compiler {
    create = "nvrtcCreateProgram"(*mut Ptr, *const c_char, *const c_char, i32, Ptr, Ptr);
    compile = "nvrtcCompileProgram"(Ptr, i32, *const *const c_char);
    log_size = "nvrtcGetProgramLogSize"(Ptr, *mut usize);
    log = "nvrtcGetProgramLog"(Ptr, *mut u8);
    binary_size = "nvrtcGetCUBINSize"(Ptr, *mut usize);
    binary = "nvrtcGetCUBIN"(Ptr, *mut u8);
    destroy = "nvrtcDestroyProgram"(*mut Ptr);
});

pub struct Gpu {
    driver: Driver,
    compiler: Compiler,
    context: Ptr,
    stream: Ptr,
    pub name: String,
    /// When set, every kernel is waited for and its time added up here, by name.
    pub times: RefCell<Option<HashMap<&'static str, (u32, f64)>>>,
}

#[derive(Clone, Copy)]
pub struct Kernel(Ptr, &'static str);

/// A recorded list of kernels. Handing over one kernel costs about 40 microseconds on Windows, and a step
/// has hundreds of them; a recording goes over as one.
pub struct Graph {
    gpu: Rc<Gpu>,
    ready: Ptr,
}

/// Memory on the card. Freed when dropped.
pub struct Buffer {
    gpu: Rc<Gpu>,
    pub at: u64,
    pub bytes: usize,
}

#[derive(Clone, Copy)]
pub enum Arg {
    At(u64),
    Int(i32),
    Real(f32),
}

fn check(code: i32, what: &str) {
    assert!(code == 0, "the graphics driver refused to {what} (error {code})");
}

/// The compiler ships inside Ollama and PyTorch. ENGINE_ROOM_NVRTC can name another folder.
fn compiler_folder() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("ENGINE_ROOM_NVRTC") {
        return Ok(p.into());
    }
    let home = std::env::var("LOCALAPPDATA").unwrap_or_default();
    let p = PathBuf::from(home).join(r"Programs\Ollama\lib\ollama\cuda_v13");
    if p.join("nvrtc64_130_0.dll").exists() {
        return Ok(p);
    }
    Err("no nvrtc64_130_0.dll found: set ENGINE_ROOM_NVRTC to a folder that has it, such as torch\\lib".into())
}

impl Gpu {
    pub fn new() -> Result<Rc<Gpu>, String> {
        let folder = compiler_folder()?;
        let path = |f: &str| folder.join(f).to_string_lossy().into_owned();
        open(&path("nvrtc-builtins64_130.dll"))?;
        let compiler = Compiler::load(&path("nvrtc64_130_0.dll"))?;
        let driver = Driver::load("nvcuda.dll")?;
        check((driver.init)(0), "start");
        let (mut device, mut context) = (0, null_mut());
        check((driver.device)(&mut device, 0), "find a card");
        let mut name = [0; 128];
        check((driver.device_name)(name.as_mut_ptr(), 128, device), "name the card");
        // 4 = block the thread while waiting, so a waiting engine does not burn a processor core
        check((driver.context)(&mut context, 4, device), "open the card");
        let mut stream = null_mut();
        check((driver.stream)(&mut stream, 0), "open a queue");
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
        Ok(Rc::new(Gpu { driver, compiler, context, stream, name, times: RefCell::default() }))
    }

    /// Turns kernel source into kernels. `defines` become the compiler's -D options.
    ///
    /// `--fmad=false` matters: otherwise the compiler decides per kernel which multiply and add pairs to
    /// fuse, and two versions of one kernel could round differently. Fused steps are written as `fmaf`.
    pub fn compile<const N: usize>(&self, source: &str, defines: &[(&str, i64)], names: [&'static str; N]) -> [Kernel; N] {
        let mut options = vec!["--gpu-architecture=sm_86".to_string(), "--fmad=false".into()];
        options.extend(defines.iter().map(|(k, v)| format!("-D{k}={v}")));
        // tests and the study build the same kernels again and again
        static KNOWN: Mutex<BTreeMap<String, Arc<Vec<u8>>>> = Mutex::new(BTreeMap::new());
        let key = format!("{options:?}{source}");
        let known = KNOWN.lock().unwrap().get(&key).cloned();
        let binary = known.unwrap_or_else(|| {
            let binary = Arc::new(self.binary(source, options));
            KNOWN.lock().unwrap().insert(key, binary.clone());
            binary
        });
        let mut module = null_mut();
        check((self.driver.module)(&mut module, binary.as_ptr()), "load a kernel");
        names.map(|name| {
            let n = CString::new(name).unwrap();
            let mut f = null_mut();
            check((self.driver.function)(&mut f, module, n.as_ptr()), "find a kernel");
            Kernel(f, name)
        })
    }

    fn binary(&self, source: &str, options: Vec<String>) -> Vec<u8> {
        let source = CString::new(source).unwrap();
        let options: Vec<CString> = options.into_iter().map(|o| CString::new(o).unwrap()).collect();
        let pointers: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
        let c = &self.compiler;
        let mut program = null_mut();
        check((c.create)(&mut program, source.as_ptr(), c"kernels".as_ptr(), 0, null_mut(), null_mut()), "read a kernel");
        let code = (c.compile)(program, pointers.len() as i32, pointers.as_ptr());
        if code != 0 {
            let mut size = 0;
            (c.log_size)(program, &mut size);
            let mut log = vec![0u8; size];
            (c.log)(program, log.as_mut_ptr());
            panic!("kernel does not compile:\n{}", String::from_utf8_lossy(&log));
        }
        let mut size = 0;
        check((c.binary_size)(program, &mut size), "size a kernel");
        let mut binary = vec![0u8; size];
        check((c.binary)(program, binary.as_mut_ptr()), "copy a kernel");
        (c.destroy)(&mut program);
        binary
    }

    /// Queues a kernel. `groups` thread groups of `size` threads each.
    pub fn run(&self, kernel: Kernel, groups: usize, size: usize, args: &[Arg]) {
        // the driver copies each argument from its own cell; smaller ones sit in the low bytes
        let mut cells: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::At(v) => v,
                Arg::Int(v) => v as u32 as u64,
                Arg::Real(v) => v.to_bits() as u64,
            })
            .collect();
        let mut list: Vec<Ptr> = cells.iter_mut().map(|c| (c as *mut u64).cast()).collect();
        let d = &self.driver;
        let start = self.times.borrow().is_some().then(|| {
            self.wait();
            Instant::now()
        });
        let code = (d.launch)(kernel.0, groups as u32, 1, 1, size as u32, 1, 1, 0, self.stream, list.as_mut_ptr(), null_mut());
        check(code, "run a kernel");
        if let (Some(start), Some(times)) = (start, self.times.borrow_mut().as_mut()) {
            self.wait();
            let t = times.entry(kernel.1).or_default();
            *t = (t.0 + 1, t.1 + start.elapsed().as_secs_f64());
        }
    }

    /// Records the kernels that `work` queues, without running them.
    pub fn record(self: &Rc<Self>, work: impl FnOnce()) -> Graph {
        let d = &self.driver;
        // 1 = look at this thread only. With 0 the driver also looks at other threads, and crashes: tests/recording.rs
        check((d.record)(self.stream, 1), "record");
        work();
        let (mut plan, mut ready) = (null_mut(), null_mut());
        check((d.recorded)(self.stream, &mut plan), "end a recording");
        check((d.prepare)(&mut ready, plan, 0), "prepare a recording");
        (d.forget_plan)(plan);
        Graph { gpu: self.clone(), ready }
    }

    pub fn play(&self, graph: &Graph) {
        check((self.driver.play)(graph.ready, self.stream), "play a recording");
    }

    pub fn wait(&self) {
        check((self.driver.wait)(), "finish its work");
    }

    pub fn free_bytes(&self) -> usize {
        let (mut free, mut total) = (0, 0);
        check((self.driver.info)(&mut free, &mut total), "tell its free memory");
        free
    }

    pub fn alloc(self: &Rc<Self>, bytes: usize) -> Buffer {
        let mut at = 0;
        let code = (self.driver.alloc)(&mut at, bytes.max(4));
        assert!(code == 0, "no room on the card for {} MB ({} MB free)", bytes >> 20, self.free_bytes() >> 20);
        check((self.driver.fill)(at, 0, bytes.max(4)), "clear memory");
        Buffer { gpu: self.clone(), at, bytes }
    }

    pub fn upload<T: Copy>(self: &Rc<Self>, data: &[T]) -> Buffer {
        let b = self.alloc(size_of_val(data));
        b.write(data);
        b
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        (self.driver.context_use)(self.context);
        (self.driver.context_destroy)(self.context);
    }
}

impl Buffer {
    pub fn write<T: Copy>(&self, data: &[T]) {
        let bytes = size_of_val(data);
        assert!(bytes <= self.bytes);
        if bytes > 0 {
            check((self.gpu.driver.upload)(self.at, data.as_ptr().cast(), bytes), "take data");
        }
    }

    /// Waits for queued kernels, then copies back.
    pub fn read<T: Copy + Default>(&self, n: usize) -> Vec<T> {
        self.read_at(0, n)
    }

    pub fn read_at<T: Copy + Default>(&self, skip: usize, n: usize) -> Vec<T> {
        let mut out = vec![T::default(); n];
        let bytes = size_of_val(&out[..]);
        assert!(skip + bytes <= self.bytes);
        if bytes > 0 {
            check((self.gpu.driver.download)(out.as_mut_ptr().cast(), self.at + skip as u64, bytes), "give data back");
        }
        out
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        (self.gpu.driver.forget_graph)(self.ready);
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        (self.gpu.driver.free)(self.at);
    }
}
