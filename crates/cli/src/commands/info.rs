use ion_hal::{Context, DeviceProfile, MemoryKind, host_memory_bytes};
use ion_kernels::KernelBuild;

use crate::report::size;

const BANDWIDTH_PROBE_BYTES: usize = 512 << 20;
const ROOFLINE_EXAMPLE_BYTES: u64 = 1_000_000_000;

pub fn info(ordinal: usize) -> anyhow::Result<()> {
    let context = Context::new(ordinal)?;
    let device = DeviceProfile::probe_with_bandwidth(&context, ordinal, BANDWIDTH_PROBE_BYTES)?;
    let memory = match device.memory {
        MemoryKind::Discrete => "discrete VRAM",
        MemoryKind::UnifiedCoherent => "unified coherent memory",
    };

    println!("GPU {}: {}", device.ordinal, device.name);
    println!("  architecture     {}, {} SMs", device.sm, device.sm_count);
    println!("  memory           {} {memory}", size(device.vram_bytes));
    println!("  L2 cache         {} MiB", device.l2_cache_bytes >> 20);
    println!(
        "  smem per block   {} KiB (opt-in)",
        device.max_shared_mem_per_block_bytes >> 10
    );
    println!(
        "  tensor cores     FP8 {}, FP4 {}",
        yes_no(device.sm.has_fp8_tensor_cores()),
        yes_no(device.sm.has_fp4_tensor_cores())
    );
    println!(
        "  driver           CUDA {}.{}",
        device.driver_version / 1000,
        device.driver_version % 1000 / 10
    );
    if let Some(host) = host_memory_bytes() {
        println!("  host RAM         {}", size(host));
    }
    if let Some(gb_s) = device.measured_bandwidth_gb_s {
        println!("  copy bandwidth   {gb_s:.0} GB/s (device-to-device, measured)");
    }
    if let Some(ceiling) = device.decode_ceiling_tokens_per_s(ROOFLINE_EXAMPLE_BYTES) {
        println!("  roofline         {ceiling:.0} tok/s per GB of weights read per token");
    }

    match ion_kernels::build() {
        KernelBuild::Built { targets } => {
            let sanity = match ion_kernels::run_sanity_kernel() {
                Ok(()) => "sanity kernel passed".to_owned(),
                Err(error) => format!("sanity kernel FAILED: {error}"),
            };
            println!("  kernels          {targets}; {sanity}");
        }
        KernelBuild::Skipped { reason } => println!("  kernels          not built: {reason}"),
    }
    Ok(())
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}
