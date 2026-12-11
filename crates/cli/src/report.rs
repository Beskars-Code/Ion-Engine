//! Human-readable output shared by commands.

use ion_engine::{ExecutionPlan, KvResidency};

use crate::session::Session;

/// Bytes in the largest binary unit that keeps the number readable.
pub fn size(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    match bytes {
        b if b >= GIB => format!("{:.2} GiB", b as f64 / GIB as f64),
        b if b >= MIB => format!("{:.1} MiB", b as f64 / MIB as f64),
        b => format!("{:.1} KiB", b as f64 / 1024.0),
    }
}

pub fn print_session(session: &Session) {
    println!("model              {}", session.model.dir.root().display());
    println!(
        "device             {} ({}, {})",
        session.device.name,
        session.device.sm,
        size(session.device.vram_bytes)
    );
    print_plan(&session.plan);
}

fn print_plan(plan: &ExecutionPlan) {
    println!("execution plan");
    println!("  weight format    {}", plan.weight_description());
    for placement in &plan.placements {
        println!(
            "  {:<16} {:>12}  {:?}",
            format!("{:?}", placement.class),
            size(placement.bytes),
            placement.pool
        );
    }
    let experts = &plan.experts;
    println!(
        "  routed experts   {}/{} resident in VRAM ({} resident, {} offloaded)",
        experts.resident_experts,
        experts.total_experts,
        size(experts.resident_bytes),
        size(experts.offloaded_bytes)
    );
    if let KvResidency::HybridPagesWithVramIndexer { hot_vram_blocks } = plan.kv_residency {
        let hot_tokens = hot_vram_blocks * ion_engine::KV_PAGE_TOKENS;
        println!(
            "  caches           {} hot VRAM ({} pages / {} tok + indexers) + {} cold PinnedHost ({:?}), {} recurrent state",
            size(plan.kv_cache_bytes),
            hot_vram_blocks,
            hot_tokens,
            size(plan.kv_host_pinned_bytes),
            plan.kv_precision,
            size(plan.recurrent_state_bytes)
        );
    } else if plan.kv_host_pinned_bytes > 0 {
        let idx_tag = if plan.compressed_indexer {
            "compressed VRAM indexer"
        } else {
            "VRAM indexer"
        };
        println!(
            "  caches           {} KV ({:?}, PinnedHost) + {} {}, {} recurrent state",
            size(plan.kv_host_pinned_bytes),
            plan.kv_precision,
            size(plan.kv_cache_bytes),
            idx_tag,
            size(plan.recurrent_state_bytes)
        );
    } else {
        let idx_tag = if plan.compressed_indexer {
            ", compressed idx"
        } else {
            ""
        };
        println!(
            "  caches           {} KV ({:?}{}), {} recurrent state",
            size(plan.kv_cache_bytes),
            plan.kv_precision,
            idx_tag,
            size(plan.recurrent_state_bytes)
        );
    }
    println!("  graph buckets    {:?}", plan.graph_buckets);
    println!("  speculation      {} draft tokens", plan.speculation_depth);
    if plan.dflash_bytes > 0 {
        println!(
            "  DFlash2          {} device, {} pinned host",
            size(plan.dflash_bytes),
            size(plan.dflash_pinned_bytes),
        );
    }
    println!("  VRAM planned     {}", size(plan.vram_bytes_planned));
}
