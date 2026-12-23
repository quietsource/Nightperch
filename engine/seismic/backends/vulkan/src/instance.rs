//! The Vulkan loader and instance.

use ash::vk;
use std::fmt;
use std::sync::{Arc, Mutex, Weak};

/// Why the Vulkan loader or instance is unusable on this host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LoaderError {
    /// `libvulkan.so.1` / `vulkan-1.dll` could not be loaded.
    Missing(String),
    /// The loader supports only Vulkan 1.0.
    Version(u32),
    Call {
        call: &'static str,
        result: vk::Result,
    },
}

impl fmt::Display for LoaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(reason) => write!(f, "the Vulkan loader is unavailable: {reason}"),
            Self::Version(version) => write!(
                f,
                "the Vulkan loader supports only {}.{}; 1.3 is required",
                vk::api_version_major(*version),
                vk::api_version_minor(*version)
            ),
            Self::Call { call, result } => write!(f, "{call} failed: {result}"),
        }
    }
}

impl std::error::Error for LoaderError {}

/// The process's Vulkan 1.3 instance while anything holds it: discovery's
/// device handles and every logical device created from it. Its last
/// holder's drop destroys it; a logical device holds it, so it outlives
/// every device created from it, and nothing can use it once destroyed.
pub struct Instance {
    entry: ash::Entry,
    instance: ash::Instance,
}

static CURRENT: Mutex<Weak<Instance>> = Mutex::new(Weak::new());

/// The process's instance, created when none is held, or why the loader is
/// unusable.
pub(crate) fn instance() -> Result<Arc<Instance>, LoaderError> {
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    if let Some(instance) = current.upgrade() {
        return Ok(instance);
    }
    let instance = Arc::new(Instance::create()?);
    *current = Arc::downgrade(&instance);
    Ok(instance)
}

/// Detach `stale` from the process's cached instance slot when it is still
/// current (e.g. after `VK_ERROR_DEVICE_LOST`: on Windows `amdvlk64.dll`,
/// pre-TDR `VkInstance`s stay poisoned even after the WDDM driver resets, so
/// the next discovery or device open must create a fresh `VkInstance`).
pub(crate) fn invalidate(stale: &Arc<Instance>) {
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    if current
        .upgrade()
        .is_some_and(|held| Arc::ptr_eq(&held, stale))
    {
        *current = Weak::new();
    }
}

/// Create a brand-new Vulkan instance and install it as the process's current
/// instance, replacing any cached pre-TDR instance. Existing holders of an
/// older `Arc<Instance>` keep it alive safely until dropped.
pub(crate) fn fresh() -> Result<Arc<Instance>, LoaderError> {
    let instance = Arc::new(Instance::create()?);
    let mut current = CURRENT.lock().expect("the instance lock is never poisoned");
    *current = Arc::downgrade(&instance);
    Ok(instance)
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every object created from the instance holds it, so none
        // is left.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Maximum attempts for a two-step Vulkan enumeration query that returns
/// `VK_INCOMPLETE` when the reported count grows between the size query and
/// the fill call (preventing an infinite loop when a buggy driver or layer
/// returns `VK_INCOMPLETE` unconditionally, unlike `ash`'s unbounded
/// `read_into_*_vector`).
const MAX_ENUMERATION_ATTEMPTS: usize = 8;

/// Run a two-step Vulkan enumeration query (`query(count, null)` then
/// `query(count, ptr)`) with a bounded retry limit on `VK_INCOMPLETE`.
///
/// Elements are initialized with `T::default()` so Vulkan output structs
/// carrying `sType`/`pNext` headers are valid on entry, and truncation to the
/// driver-reported count never exposes uninitialized memory.
pub(crate) fn enumerate_bounded<N, T>(
    call: &'static str,
    mut query: impl FnMut(&mut N, *mut T) -> vk::Result,
) -> Result<Vec<T>, vk::Result>
where
    N: Copy + Default + TryInto<usize>,
    <N as TryInto<usize>>::Error: fmt::Debug,
    T: Default + Clone,
{
    for attempt in 1..=MAX_ENUMERATION_ATTEMPTS {
        let mut count = N::default();
        let size_result = query(&mut count, std::ptr::null_mut());
        if size_result != vk::Result::SUCCESS {
            return Err(size_result);
        }
        let capacity = count
            .try_into()
            .expect("Vulkan enumeration count fits in usize");
        if capacity == 0 {
            return Ok(Vec::new());
        }
        let mut data = vec![T::default(); capacity];
        let result = query(&mut count, data.as_mut_ptr());
        if result == vk::Result::SUCCESS {
            let written = count
                .try_into()
                .expect("Vulkan enumeration count fits in usize");
            data.truncate(written);
            return Ok(data);
        }
        if result != vk::Result::INCOMPLETE {
            return Err(result);
        }
        tracing::debug!(
            call,
            attempt,
            max_attempts = MAX_ENUMERATION_ATTEMPTS,
            capacity,
            "Vulkan enumeration returned VK_INCOMPLETE; retrying"
        );
    }
    tracing::warn!(
        call,
        attempts = MAX_ENUMERATION_ATTEMPTS,
        "Vulkan enumeration persistently returned VK_INCOMPLETE; aborting retry loop"
    );
    Err(vk::Result::INCOMPLETE)
}

impl Instance {
    fn create() -> Result<Self, LoaderError> {
        tracing::debug!("loading Vulkan loader library");
        // SAFETY: loading the system Vulkan loader library.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| LoaderError::Missing(error.to_string()))?;
        let version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|result| LoaderError::Call {
                call: "vkEnumerateInstanceVersion",
                result,
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        if vk::api_version_major(version) == 1 && vk::api_version_minor(version) == 0 {
            return Err(LoaderError::Version(version));
        }
        tracing::debug!(
            loader_version = format_args!(
                "{}.{}.{}",
                vk::api_version_major(version),
                vk::api_version_minor(version),
                vk::api_version_patch(version)
            ),
            "creating Vulkan 1.3 instance"
        );
        let application = vk::ApplicationInfo::default()
            .application_name(c"seismic")
            .engine_name(c"seismic")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(|result| LoaderError::Call {
                call: "vkCreateInstance",
                result,
            })?;
        tracing::debug!("Vulkan instance created");
        Ok(Self { entry, instance })
    }

    pub(crate) fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    pub(crate) fn raw(&self) -> &ash::Instance {
        &self.instance
    }

    pub(crate) fn physical_devices(&self) -> Result<Vec<vk::PhysicalDevice>, LoaderError> {
        tracing::debug!("enumerating Vulkan physical devices");
        let devices = enumerate_bounded::<u32, vk::PhysicalDevice>(
            "vkEnumeratePhysicalDevices",
            |count, data| unsafe {
                (self.instance.fp_v1_0().enumerate_physical_devices)(
                    self.instance.handle(),
                    count,
                    data,
                )
            },
        )
        .map_err(|result| LoaderError::Call {
            call: "vkEnumeratePhysicalDevices",
            result,
        })?;
        tracing::debug!(count = devices.len(), "enumerated Vulkan physical devices");
        Ok(devices)
    }
}
