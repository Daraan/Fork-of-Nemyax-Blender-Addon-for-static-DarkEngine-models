//! Files dragged over and dropped on the window, and the wheel: what miniquad 0.4.11 loses on Windows.
//! It takes WM_DROPFILES but never reports the files (and panics on a folder), and keeps only the last wheel message of
//! a frame, of which a touchpad sends many.

use macroquad::prelude::Vec2;
use std::path::PathBuf;

/// The files dropped since the last call, and where (None: not known).
pub fn dropped() -> Vec<(PathBuf, Option<Vec2>)> {
    #[cfg(windows)]
    {
        let taken = windows::DROPPED.lock().map(|mut d| std::mem::take(&mut *d)).unwrap_or_default();
        taken.into_iter().map(|(f, p)| (f, Some(windows::to_view(p)))).collect()
    }
    #[cfg(not(windows))]
    macroquad::prelude::get_dropped_files().into_iter().filter_map(|f| Some((f.path?, None))).collect()
}

/// The files being dragged over the window right now, and where. Only known on Windows.
pub fn hovering() -> Option<(Vec<PathBuf>, Vec2)> {
    #[cfg(windows)]
    return windows::HOVER.lock().ok()?.clone().map(|(files, p)| (files, windows::to_view(p)));
    #[cfg(not(windows))]
    None
}

/// How far the wheel turned since the last frame, in notches; a touchpad gives small parts of one.
pub fn wheel() -> f32 {
    #[cfg(windows)]
    return windows::WHEEL.swap(0, std::sync::atomic::Ordering::Relaxed) as f32 / 120.0;
    #[cfg(not(windows))]
    macroquad::prelude::mouse_wheel().1.clamp(-1.0, 1.0)
}

/// Starts listening on this window; call it from the window's thread. A second call does nothing.
#[cfg(windows)]
pub use windows::listen;

#[cfg(windows)]
mod windows {
    use super::*;
    use macroquad::prelude::vec2;
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicI32, AtomicIsize, Ordering::Relaxed};

    type Files = Vec<PathBuf>;
    pub static DROPPED: Mutex<Vec<(PathBuf, [i32; 2])>> = Mutex::new(Vec::new());
    pub static HOVER: Mutex<Option<(Files, [i32; 2])>> = Mutex::new(None);
    pub static WHEEL: AtomicI32 = AtomicI32::new(0);
    static WINDOW: AtomicIsize = AtomicIsize::new(0);
    static WINDOW_PROC: AtomicIsize = AtomicIsize::new(0);

    unsafe extern "system" {
        #[cfg_attr(target_pointer_width = "32", link_name = "SetWindowLongW")]
        fn SetWindowLongPtrW(window: isize, index: i32, value: isize) -> isize;
        fn CallWindowProcW(proc: isize, window: isize, message: u32, wparam: usize, lparam: isize) -> isize;
        fn GetCursorPos(point: *mut [i32; 2]) -> i32;
        fn ScreenToClient(window: isize, point: *mut [i32; 2]) -> i32;
    }
    #[link(name = "shell32")]
    unsafe extern "system" {
        fn DragQueryFileW(drop: usize, file: u32, name: *mut u16, room: u32) -> u32;
        fn DragQueryPoint(drop: usize, point: *mut [i32; 2]) -> i32;
        fn DragFinish(drop: usize);
    }
    #[link(name = "ole32")]
    unsafe extern "system" {
        fn OleInitialize(reserved: *mut c_void) -> i32;
        fn RegisterDragDrop(window: isize, target: *const Target) -> i32;
        fn ReleaseStgMedium(medium: *mut Medium);
    }

    pub fn to_view(p: [i32; 2]) -> Vec2 {
        vec2(p[0] as f32, p[1] as f32) / macroquad::miniquad::window::dpi_scale()
    }

    pub fn listen(window: isize) {
        if window == 0 || WINDOW.swap(window, Relaxed) != 0 {
            return;
        }
        // -4: the window procedure; ours only runs from this thread's message loop, after the store
        WINDOW_PROC.store(unsafe { SetWindowLongPtrW(window, -4, window_proc as *const () as isize) }, Relaxed);
        // tells where the files are before they are dropped. If it fails, WM_DROPFILES still brings them
        unsafe {
            OleInitialize(std::ptr::null_mut());
            RegisterDragDrop(window, &TARGET);
        }
    }

    /// The paths of a CF_HDROP handle.
    unsafe fn paths(drop: usize) -> Files {
        use std::os::windows::ffi::OsStringExt;
        let count = unsafe { DragQueryFileW(drop, u32::MAX, std::ptr::null_mut(), 0) };
        (0..count).map(|i| {
            let mut name = vec![0u16; unsafe { DragQueryFileW(drop, i, std::ptr::null_mut(), 0) } as usize + 1];
            let n = unsafe { DragQueryFileW(drop, i, name.as_mut_ptr(), name.len() as u32) } as usize;
            std::ffi::OsString::from_wide(&name[..n]).into()
        }).collect()
    }

    fn dropped(files: Files, point: [i32; 2]) {
        if let Ok(mut d) = DROPPED.lock() {
            d.extend(files.into_iter().map(|f| (f, point)));
        }
    }

    /// A frame for what just happened: the window draws only when macroquad hears of something, and of these it does not.
    fn wake() {
        // not in a test, which has no window
        if WINDOW.load(Relaxed) != 0 {
            macroquad::miniquad::window::schedule_update();
        }
    }

    unsafe extern "system" fn window_proc(window: isize, message: u32, wparam: usize, lparam: isize) -> isize {
        match message {
            // WM_PAINT (uncovered), WM_CLOSE (the question about unsaved changes), WM_KEYUP, WM_SYSKEYUP, WM_MOUSELEAVE
            0xF | 0x10 | 0x101 | 0x105 | 0x2A3 => wake(),
            0x233 => { // WM_DROPFILES
                wake();
                let mut point = [0i32; 2];
                unsafe {
                    DragQueryPoint(wparam, &mut point);
                    dropped(paths(wparam), point);
                    DragFinish(wparam);
                }
                return 0;
            }
            0x20A => { // WM_MOUSEWHEEL
                WHEEL.fetch_add((wparam >> 16) as u16 as i16 as i32, Relaxed);
            }
            _ => {}
        }
        unsafe { CallWindowProcW(WINDOW_PROC.load(Relaxed), window, message, wparam, lparam) }
    }

    // OLE's IDropTarget by hand: one static object, so its reference count does not matter

    #[repr(C)]
    struct Format { format: u16, device: *mut c_void, aspect: u32, index: i32, medium: u32 }
    #[repr(C)]
    struct Medium { kind: u32, handle: usize, release: *mut c_void }
    /// The first four entries of IDataObject.
    #[repr(C)]
    struct DataTable { unknown: [usize; 3], get_data: unsafe extern "system" fn(Data, *const Format, *mut Medium) -> i32 }
    type Data = *mut *const DataTable;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point { x: i32, y: i32 }
    type This = *const Target;
    #[repr(C)]
    struct TargetTable {
        query: unsafe extern "system" fn(This, *const [u8; 16], *mut This) -> i32,
        add: unsafe extern "system" fn(This) -> u32,
        release: unsafe extern "system" fn(This) -> u32,
        enter: unsafe extern "system" fn(This, Data, u32, Point, *mut u32) -> i32,
        over: unsafe extern "system" fn(This, u32, Point, *mut u32) -> i32,
        leave: unsafe extern "system" fn(This) -> i32,
        drop: unsafe extern "system" fn(This, Data, u32, Point, *mut u32) -> i32,
    }
    #[repr(C)]
    struct Target(&'static TargetTable);
    static TARGET: Target = Target(&TargetTable { query, add: count, release: count, enter, over, leave, drop: drop_files });

    unsafe extern "system" fn query(this: This, id: *const [u8; 16], out: *mut This) -> i32 {
        // IUnknown is 00000000-0000-0000-C000-000000000046, IDropTarget 00000122-...
        let mut known = [0, 0, 0, 0, 0, 0, 0, 0, 0xC0, 0, 0, 0, 0, 0, 0, 0x46];
        let id = unsafe { *id };
        let unknown = id == known;
        (known[0], known[1]) = (0x22, 0x01);
        let ours = unknown || id == known;
        unsafe { *out = if ours { this } else { std::ptr::null() } };
        if ours { 0 } else { 0x80004002u32 as i32 } // E_NOINTERFACE
    }

    unsafe extern "system" fn count(_: This) -> u32 {
        1
    }

    unsafe fn files(data: Data) -> Files {
        let format = Format { format: 15, device: std::ptr::null_mut(), aspect: 1, index: -1, medium: 1 }; // CF_HDROP in memory
        let mut medium = Medium { kind: 0, handle: 0, release: std::ptr::null_mut() };
        unsafe {
            if data.is_null() || ((**data).get_data)(data, &format, &mut medium) != 0 {
                return Vec::new();
            }
            let files = paths(medium.handle);
            ReleaseStgMedium(&mut medium);
            files
        }
    }

    /// The mouse in the window. Not the point OLE gives: that one ignores this window's display scaling.
    fn cursor() -> [i32; 2] {
        let mut p = [0i32; 2];
        unsafe {
            GetCursorPos(&mut p);
            ScreenToClient(WINDOW.load(Relaxed), &mut p);
        }
        p
    }

    unsafe extern "system" fn enter(_: This, data: Data, _: u32, _: Point, effect: *mut u32) -> i32 {
        wake();
        let files = unsafe { files(data) };
        let any = !files.is_empty();
        if let Ok(mut h) = HOVER.lock() {
            *h = any.then(|| (files, cursor()));
        }
        unsafe { *effect = any as u32 }; // 1: copy, 0: refuse
        0
    }

    unsafe extern "system" fn over(_: This, _: u32, _: Point, effect: *mut u32) -> i32 {
        wake();
        let mut any = false;
        if let Ok(mut h) = HOVER.lock() {
            if let Some(h) = h.as_mut() {
                (h.1, any) = (cursor(), true);
            }
        }
        unsafe { *effect = any as u32 };
        0
    }

    unsafe extern "system" fn leave(_: This) -> i32 {
        wake();
        if let Ok(mut h) = HOVER.lock() {
            *h = None;
        }
        0
    }

    unsafe extern "system" fn drop_files(this: This, data: Data, _: u32, _: Point, effect: *mut u32) -> i32 {
        let files = unsafe { files(data) };
        unsafe {
            *effect = !files.is_empty() as u32;
            leave(this);
        }
        dropped(files, cursor());
        0
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalAlloc(flags: u32, bytes: usize) -> usize;
            fn GlobalLock(memory: usize) -> *mut u8;
            fn GlobalUnlock(memory: usize) -> i32;
        }

        unsafe extern "system" fn two_files(_: Data, _: *const Format, out: *mut Medium) -> i32 {
            // DROPFILES: offset of the names, point, not client, wide; then the names, each and the list ended by 0
            let mut bytes: Vec<u8> = [20u32, 0, 0, 0, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
            bytes.extend("C:\\a\\öak.png\0C:\\b.bin\0\0".encode_utf16().flat_map(u16::to_le_bytes));
            unsafe {
                let memory = GlobalAlloc(2, bytes.len());
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), GlobalLock(memory), bytes.len());
                GlobalUnlock(memory);
                *out = Medium { kind: 1, handle: memory, release: std::ptr::null_mut() };
            }
            0
        }

        unsafe extern "system" fn no_files(_: Data, _: *const Format, _: *mut Medium) -> i32 {
            -1
        }

        /// The calls OLE makes for a drag, through the table it gets.
        #[test]
        fn a_drag_is_seen_before_and_after_the_drop() {
            let hover = || HOVER.lock().unwrap().as_ref().map(|h| h.0.clone());
            let want = vec![PathBuf::from("C:\\a\\öak.png"), PathBuf::from("C:\\b.bin")];
            let (t, p, mut effect) = (TARGET.0, Point { x: 0, y: 0 }, 9);
            let (mut good, mut bad) = (
                &DataTable { unknown: [0; 3], get_data: two_files } as *const _,
                &DataTable { unknown: [0; 3], get_data: no_files } as *const _,
            );
            unsafe {
                (t.enter)(&TARGET, &mut bad, 0, p, &mut effect);
                assert_eq!((hover(), effect), (None, 0));
                (t.enter)(&TARGET, &mut good, 0, p, &mut effect);
                assert_eq!((hover(), effect), (Some(want.clone()), 1));
                (t.leave)(&TARGET);
                assert_eq!(hover(), None);
                (t.enter)(&TARGET, &mut good, 0, p, &mut effect);
                (t.over)(&TARGET, 0, p, &mut effect);
                (t.drop)(&TARGET, &mut good, 0, p, &mut effect);
                assert_eq!((hover(), effect), (None, 1));
                assert_eq!(DROPPED.lock().unwrap().drain(..).map(|d| d.0).collect::<Vec<_>>(), want);
                let mut out = std::ptr::null();
                assert_eq!((t.query)(&TARGET, &[7; 16], &mut out), 0x80004002u32 as i32);
                assert!(out.is_null());
            }
        }
    }
}
