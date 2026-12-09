//! Lossless dynamic `M <= 16` speculative tree verification and commit (Stage 2b).
//!
//! Verifies all nodes of a DFS-ordered [`DraftTree`] in ONE captured `M = 16` CUDA Graph
//! (sharing weight-bandwidth-bound dense, `lm_head`, and `W3` routed-expert reads across
//! all 16 tree nodes with zero KV cache pollution/rollback), then commits ONLY the
//! winning root-to-leaf accepted path into GDN recurrent state, paged QSA KV cache,
//! PLE dilated conv tail, and DFlash2 context KV.

use std::mem::{offset_of, size_of};

use ion_hal::{GraphCapture, Region};
use ion_kernels::linear::WeightFormat;
use ion_kernels::ops::{
    DilatedConvArgs, GdnCommitLayer, GdnConvArgs, GdnRecurrenceArgs, GroupedRmsNormArgs,
    HeadNormRopeArgs, KvAppendArgs, KvAppendQuantArgs, MAX_TREE_NODES, PleGatedValueArgs,
    PleGatherGpuArgs, QsaCompressIdxArgs, QsaFlashDecodeArgs, QsaIndexCompressedArgs,
    QsaIndexOfficialArgs, QsaStageKvArgs, SampleArgs, TreeAcceptedPath, TreeVerifyMeta,
};
use ion_model::{FfnSpec, MixerSpec};

use super::spec_sample::{DRAW_SEED_STRIDE, sampling_seed};
use super::{
    EngineError, LayerPleWeights, MixerWeights, PleSource, QSA_DECODE_SPLITS, Qwen4Runtime, Result,
    SamplingParams, SequenceId, append_ple_row_for_token, run_final_norm, run_hyperconn_in,
    run_hyperconn_out, run_moe_ffn,
};
use crate::plan::KvPrecision;
use crate::runtime::scratch::{LM_ARGMAX_BLOCKS, kv_row_and_scale_bytes};
use crate::speculative::DraftTree;

impl Qwen4Runtime {
    /// Returns true when the loaded target + drafter + rollback ring support lossless
    /// dynamic `M <= 16` tree verification.
    pub(crate) fn tree_verify_enabled(&self) -> bool {
        if self.dflash.is_none() || self.weights.mtp.is_some() {
            return false;
        }
        let Some(ring) = &self.spec_ring else {
            return false;
        };
        if ring.tree_gdn_checkpoints.is_none() || ring.replay.is_empty() {
            return false;
        }
        for (layer_idx, layer) in self.config.layers.iter().enumerate() {
            match (&layer.mixer, &self.weights.layers[layer_idx].mixer) {
                (MixerSpec::GatedDeltaNet { head_dim, .. }, MixerWeights::GatedDeltaNet(_)) => {
                    if *head_dim != 128 || ring.replay.get(layer_idx).is_none_or(Option::is_none) {
                        return false;
                    }
                }
                (MixerSpec::SparseAttention { head_dim, .. }, MixerWeights::SparseAttention(w)) => {
                    if *head_dim != 256
                        || w.idx_k_norm.is_none()
                        || ring.tree_qsa_kv.get(layer_idx).is_none_or(Option::is_none)
                    {
                        return false;
                    }
                }
                _ => return false,
            }
            if matches!(
                self.weights.layers[layer_idx].ple,
                Some(LayerPleWeights::Official { .. })
            ) && ring.tree_ple_in.is_none()
            {
                return false;
            }
        }
        true
    }

    /// Verifies a DFS-ordered [`DraftTree`] (`<= 16` nodes) in one batched target pass,
    /// selects the exact lossless accepted path (greedy argmax or depth-seeded GPU
    /// sampling bit-for-bit identical to standard autoregressive decode), and commits
    /// ONLY the winning path's recurrent, paged KV, PLE, and DFlash2 state.
    ///
    /// Returns `(committed_tokens, emitted_tokens)` where `committed_tokens.len() == emitted_tokens.len()`.
    pub(crate) fn verify_tree(
        &mut self,
        id: SequenceId,
        tree: &DraftTree,
        sampling: &SamplingParams,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let slot = *self
            .slot_map
            .get(&id)
            .ok_or(EngineError::InvalidSequence(id.0))?;
        let n = tree.len();
        if n == 0 || n > MAX_TREE_NODES || n > self.scratch.max_tokens {
            return Err(EngineError::DoesNotFit {
                what: "speculative tree verification nodes",
                needed: n as u64,
                available: MAX_TREE_NODES.min(self.scratch.max_tokens) as u64,
            });
        }

        let base_pos = self.slots[slot].pos();
        let max_depth = tree.depths.iter().copied().max().unwrap_or(0) as usize;
        let end_len = base_pos + max_depth + 1;
        let cap = self.max_context.min(self.slots[slot].kv_capacity_tokens());
        if end_len > cap {
            return Err(EngineError::SequenceOverflow {
                len: end_len,
                max: cap,
            });
        }
        for &tok in &tree.tokens {
            if tok >= self.config.vocab_size {
                return Err(EngineError::InvalidTokenId {
                    token: tok,
                    vocab_size: self.config.vocab_size,
                });
            }
        }

        // Build per-tree metadata for GDN conv/checkpoints, QSA ancestor masks/depths, and PLE conv.
        let conv_k = self
            .config
            .layers
            .iter()
            .find_map(|l| match l.mixer {
                MixerSpec::GatedDeltaNet { conv_kernel, .. } => Some(conv_kernel),
                MixerSpec::SparseAttention { .. } => None,
            })
            .unwrap_or(4);
        let (ple_k, ple_dilation) = self
            .weights
            .layers
            .iter()
            .find_map(|l| match l.ple {
                Some(LayerPleWeights::Official {
                    conv_kernel,
                    dilation,
                    ..
                }) => Some((conv_kernel, dilation)),
                _ => None,
            })
            .unwrap_or((2, 1));
        let meta = tree.build_gpu_meta(conv_k, ple_k, ple_dilation);

        let token_bytes: Vec<u8> = tree.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.prepare_tiered_step()?;
        self.decode_inputs.upload_async(
            &token_bytes,
            base_pos as u32,
            &self.scratch.token_ids,
            &self.scratch.decode_pos,
            &self.stream,
        )?;
        self.upload_tree_meta_async(&meta)?;
        self.enqueue_ple_prefetch_tree(slot, tree)?;
        if let Some(ring) = &self.ple_ring {
            self.stream.wait_event(&ring.ple_ready)?;
        }

        // Capture ONE reusable CUDA Graph for the steady-state M=16 slot-0 shape.
        let full_tree_graph = slot == 0 && n == MAX_TREE_NODES;
        if full_tree_graph && self.graphs.verify_tree_warmed {
            if self.graphs.verify_tree.is_none() {
                self.stream.synchronize()?;
                let capture = GraphCapture::begin(&self.stream)?;
                self.record_verify_tree(slot, base_pos, n)?;
                self.graphs.verify_tree = Some(capture.finish()?);
            }
            self.graphs
                .verify_tree
                .as_ref()
                .expect("captured tree verification")
                .replay(&self.stream)?;
        } else {
            self.record_verify_tree(slot, base_pos, n)?;
            if full_tree_graph {
                self.graphs.verify_tree_warmed = true;
            }
        }
        if let Some(ring) = &mut self.ple_ring {
            ring.ple_consumed.record(&self.stream)?;
            ring.has_consumed = true;
        }
        self.last_logits_rows = n;
        self.mark_tiered_step_logged(n)?;

        let greedy = sampling.temperature <= 0.0 || sampling.top_k == 1;
        if !greedy {
            let first_draw = self.slot_draw_counters[slot].wrapping_add(1);
            let vocab = self.config.vocab_size;
            let depths_ptr = self
                .scratch
                .tree_meta
                .device_ptr()
                .offset(offset_of!(TreeVerifyMeta, node_depths));
            let workspace = &self.scratch.qkv_conv;
            let row_scratch_bytes = vocab.next_multiple_of(2) as usize * 4;
            let max_chunk = (workspace.bytes() / row_scratch_bytes).clamp(1, n);
            let mut offset = 0usize;
            while offset < n {
                let count = (n - offset).min(max_chunk);
                let chunk_batched = if count >= 2 {
                    let row_args = SampleArgs {
                        logits: self
                            .scratch
                            .logits
                            .device_ptr()
                            .offset(offset * vocab as usize * 2),
                        scratch_probs: workspace.device_ptr(),
                        out_token: self.scratch.sampled_token.device_ptr().offset(offset * 4),
                        vocab_size: vocab,
                        temperature: sampling.temperature,
                        top_k: sampling.top_k,
                        top_p: sampling.top_p,
                        seed: sampling_seed(sampling, first_draw),
                    };
                    // SAFETY: logit chunk, `tree_meta.node_depths[offset..]`, and workspace are live.
                    unsafe {
                        self.ops.try_sample_logits_tree(
                            &self.stream,
                            row_args,
                            count as u32,
                            workspace.bytes(),
                            DRAW_SEED_STRIDE,
                            depths_ptr.offset(offset * 4),
                        )?
                    }
                } else {
                    false
                };
                if !chunk_batched {
                    for row in offset..(offset + count) {
                        let depth = tree.depths[row];
                        let args = SampleArgs {
                            logits: self
                                .scratch
                                .logits
                                .device_ptr()
                                .offset(row * vocab as usize * 2),
                            scratch_probs: self.scratch.sample_probs.device_ptr(),
                            out_token: self.scratch.sampled_token.device_ptr().offset(row * 4),
                            vocab_size: vocab,
                            temperature: sampling.temperature,
                            top_k: sampling.top_k,
                            top_p: sampling.top_p,
                            seed: sampling_seed(
                                sampling,
                                first_draw.wrapping_add(u64::from(depth)),
                            ),
                        };
                        // SAFETY: single-row fallback buffers are sized for `vocab`.
                        unsafe { self.ops.sample_logits(&self.stream, args)? };
                    }
                }
                offset += count;
            }
        }

        let use_typical = matches!(
            self.acceptance_policy,
            crate::speculative::AcceptancePolicy::TypicalRatio { ratio } if ratio > 0.0
        );
        if use_typical {
            let parents_ptr = self
                .scratch
                .tree_meta
                .device_ptr()
                .offset(offset_of!(TreeVerifyMeta, gdn_parent));
            // SAFETY: `lm_argmax_val` is idle after argmax/sampling and holds >= 32 floats.
            unsafe {
                self.ops.tree_edge_logits(
                    &self.stream,
                    self.scratch.logits.device_ptr(),
                    self.scratch.token_ids.device_ptr(),
                    parents_ptr,
                    self.scratch.sampled_token.device_ptr(),
                    self.scratch.lm_argmax_val.device_ptr(),
                    n as u32,
                    self.config.vocab_size,
                )?;
            }
        }

        let mut raw_tokens = vec![0u8; n * 4];
        self.scratch
            .sampled_token
            .read_to_host_on_stream(&mut raw_tokens, &self.stream)?;
        let edge_logits = if use_typical {
            let mut raw_logits = [0u8; 32 * 4];
            self.scratch
                .lm_argmax_val
                .subregion(0, 32 * 4)?
                .read_to_host_on_stream(&mut raw_logits, &self.stream)?;
            let mut vals = [0.0f32; 32];
            for (dst, chunk) in vals.iter_mut().zip(raw_logits.chunks_exact(4)) {
                *dst = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            Some(vals)
        } else {
            None
        };
        self.flush_tiered_expert_log(true)?;
        let target_tokens: Vec<u32> = raw_tokens
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let (accepted_nodes, emitted) = tree.accept_path_with_policy(
            &target_tokens,
            edge_logits.as_ref().map(|v| v.as_slice()),
            self.acceptance_policy,
            sampling.temperature,
        );
        let committed_tokens: Vec<u32> =
            accepted_nodes.iter().map(|&idx| tree.tokens[idx]).collect();
        self.commit_tree_path(slot, base_pos, &accepted_nodes, &committed_tokens)?;
        if !greedy {
            self.slot_draw_counters[slot] =
                self.slot_draw_counters[slot].wrapping_add(emitted.len() as u64);
        }
        Ok((committed_tokens, emitted))
    }

    fn upload_tree_meta_async(&self, meta: &TreeVerifyMeta) -> Result<()> {
        // SAFETY: `TreeVerifyMeta` is `#[repr(C)]` of `u32`/`i32` arrays with no padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (meta as *const TreeVerifyMeta).cast::<u8>(),
                size_of::<TreeVerifyMeta>(),
            )
        };
        self.scratch
            .tree_meta
            .write_from_host_on_stream(bytes, &self.stream)?;
        Ok(())
    }

    fn enqueue_ple_prefetch_tree(&mut self, slot: usize, tree: &DraftTree) -> Result<()> {
        let n = tree.len();
        if let Some(uple) = &self.weights.unified_ple {
            let prefix = &self.slots[slot].token_history;
            let mut triples = Vec::with_capacity(n * 12);
            let mut suffix = Vec::with_capacity(3);
            for node in 0..n {
                fill_branch_suffix(prefix, tree, node, 3, &mut suffix);
                let len = suffix.len();
                let t0 = if len >= 3 { suffix[len - 3] } else { 0 };
                let t1 = if len >= 2 { suffix[len - 2] } else { 0 };
                let t2 = suffix[len - 1];
                triples.extend_from_slice(&t0.to_le_bytes());
                triples.extend_from_slice(&t1.to_le_bytes());
                triples.extend_from_slice(&t2.to_le_bytes());
            }
            self.scratch
                .ple_triples
                .write_from_host_on_stream(&triples, &self.stream)?;
            // SAFETY: `unified_ple` lives in `UnifiedCoherentArena` and `ple_gathered` holds `n * row_dim`.
            unsafe {
                self.ops.ple_gather_gpu(
                    &self.stream,
                    PleGatherGpuArgs {
                        table: uple.table,
                        scale_inv: uple.scale_inv,
                        triples: self.scratch.ple_triples.device_ptr(),
                        out: self.scratch.ple_gathered.device_ptr(),
                        tokens: n as u32,
                        row_dim: uple.row_dim,
                        num_entries: uple.num_entries,
                        rows_per_token: uple.rows_per_token,
                        is_fp8: uple.is_fp8,
                    },
                )?;
            }
            return Ok(());
        }

        let (Some(ple), Some(ring)) = (&self.config.ple, &mut self.ple_ring) else {
            return Ok(());
        };
        self.scratch.host_ple_bf16.clear();
        let prefix = &self.slots[slot].token_history;
        match &ring.source {
            PleSource::Official(official) => {
                let mut suffix = Vec::with_capacity(official.ngram_size);
                for node in 0..n {
                    fill_branch_suffix(prefix, tree, node, official.ngram_size, &mut suffix);
                    official.append_row_for_token(
                        &self.model,
                        &suffix,
                        suffix.len() - 1,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
            PleSource::Legacy {
                table_name,
                scale_name,
                is_fp8,
            } => {
                let (_, table_bytes) = self
                    .model
                    .weights
                    .tensor(table_name)
                    .ok_or_else(|| EngineError::MissingWeight(table_name.clone()))?;
                let scale_bytes = if *is_fp8 {
                    self.model
                        .weights
                        .tensor(scale_name)
                        .map(|(_, bytes)| bytes)
                } else {
                    None
                };
                let mut suffix = Vec::with_capacity(3);
                for node in 0..n {
                    fill_branch_suffix(prefix, tree, node, 3, &mut suffix);
                    append_ple_row_for_token(
                        table_bytes,
                        scale_bytes,
                        *is_fp8,
                        ple.row_dim as usize,
                        ple.rows,
                        ple.rows_per_token,
                        &suffix,
                        suffix.len() - 1,
                        &mut self.scratch.host_ple_bf16,
                    );
                }
            }
        }
        self.submit_ple_staging_copy()
    }

    fn record_verify_tree(&self, slot: usize, base_pos: usize, n: usize) -> Result<()> {
        let n_u32 = n as u32;
        let h = self.config.hidden_size;
        let br = self.config.hyper_branches;
        let bh = br * h;
        let ring = self
            .spec_ring
            .as_ref()
            .expect("tree verify requires speculative rollback ring");
        let gdn_ckpts = ring
            .tree_gdn_checkpoints
            .as_ref()
            .expect("tree verify requires GDN checkpoint stack")
            .device_ptr();
        let meta_base = self.scratch.tree_meta.device_ptr();
        let node_depths_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, node_depths));
        let ancestor_masks_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, ancestor_masks));
        let gdn_save_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, gdn_save_slot));
        let gdn_load_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, gdn_load_slot));
        let conv_anc_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, conv_anc));
        let ple_anc_ptr = meta_base.offset(offset_of!(TreeVerifyMeta, ple_anc));
        let pos_ptr = Some(self.scratch.decode_pos.device_ptr());
        let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
        let scores_stride = self.scratch.max_num_blocks as u32;
        let kv_mode = match self.kv_precision {
            KvPrecision::Bf16 => 0u32,
            KvPrecision::Fp8 => 1u32,
            KvPrecision::Nvfp4 => 2u32,
        };

        // SAFETY: `n <= MAX_TREE_NODES <= scratch.max_tokens` and token IDs were validated.
        unsafe {
            self.ops.embed_gather(
                &self.stream,
                self.weights.embed_tokens,
                self.scratch.token_ids.device_ptr(),
                self.scratch.embed.device_ptr(),
                n_u32,
                h,
            )?;
            self.ops.expand_branches(
                &self.stream,
                self.scratch.embed.device_ptr(),
                self.scratch.residual_stream.device_ptr(),
                n_u32,
                br,
                h,
            )?;
        }

        for layer_idx in 0..self.config.layers.len() {
            // 1. Official PLE with read-only tree dilated short-conv.
            if let Some(LayerPleWeights::Official {
                key_proj,
                value_proj,
                norm_key,
                norm_query,
                norm_conv,
                conv_w,
                conv_kernel,
                dilation,
            }) = &self.weights.layers[layer_idx].ple
            {
                let ple_in_ptr = ring
                    .tree_ple_in
                    .as_ref()
                    .expect("tree verify requires tree_ple_in")
                    .device_ptr();
                let tail = self.slots[slot]
                    .ple_conv_tail
                    .as_ref()
                    .expect("PLE conv tail allocated when PLE enabled");
                // SAFETY: tree PLE scratch and `tree_ple_in` hold `n <= 16` rows.
                unsafe {
                    self.linear.forward(
                        &self.stream,
                        key_proj,
                        self.scratch.ple_gathered.device_ptr(),
                        self.scratch.hc_mix_up.device_ptr(),
                        n,
                    )?;
                    self.ops.grouped_rmsnorm(
                        &self.stream,
                        GroupedRmsNormArgs {
                            x: self.scratch.hc_mix_up.device_ptr(),
                            weight: *norm_key,
                            out: self.scratch.hc_mix_up.device_ptr(),
                            tokens: n_u32,
                            groups: br,
                            group_dim: h,
                            eps: self.config.rms_norm_eps,
                        },
                    )?;
                    self.linear.forward(
                        &self.stream,
                        value_proj,
                        self.scratch.ple_gathered.device_ptr(),
                        self.scratch.ple_val.device_ptr(),
                        n,
                    )?;
                    self.ops.grouped_rmsnorm(
                        &self.stream,
                        GroupedRmsNormArgs {
                            x: self.scratch.residual_stream.device_ptr(),
                            weight: *norm_query,
                            out: self.scratch.hc_normed.device_ptr(),
                            tokens: n_u32,
                            groups: br,
                            group_dim: h,
                            eps: self.config.rms_norm_eps,
                        },
                    )?;
                    self.ops.ple_gated_value(
                        &self.stream,
                        PleGatedValueArgs {
                            key_normed: self.scratch.hc_mix_up.device_ptr(),
                            query_normed: self.scratch.hc_normed.device_ptr(),
                            value: self.scratch.ple_val.device_ptr(),
                            out: self.scratch.ple_conv_in.device_ptr(),
                            tokens: n_u32,
                            branches: br,
                            hidden: h,
                        },
                    )?;
                    self.ops.grouped_rmsnorm(
                        &self.stream,
                        GroupedRmsNormArgs {
                            x: self.scratch.ple_conv_in.device_ptr(),
                            weight: *norm_conv,
                            out: ple_in_ptr,
                            tokens: n_u32,
                            groups: br,
                            group_dim: h,
                            eps: self.config.rms_norm_eps,
                        },
                    )?;
                    self.ops.dilated_conv1d_silu_tree(
                        &self.stream,
                        DilatedConvArgs {
                            x_in: ple_in_ptr,
                            conv_w: *conv_w,
                            conv_tail: tail.device_ptr(),
                            x_out: self.scratch.ple_conv_out.device_ptr(),
                            tokens: n_u32,
                            channels: bh,
                            conv_k: *conv_kernel,
                            dilation: *dilation,
                        },
                        ple_anc_ptr,
                    )?;
                    self.ops.add_inplace(
                        &self.stream,
                        self.scratch.residual_stream.device_ptr(),
                        self.scratch.ple_conv_in.device_ptr(),
                        n_u32 * bh,
                    )?;
                    self.ops.add_inplace(
                        &self.stream,
                        self.scratch.residual_stream.device_ptr(),
                        self.scratch.ple_conv_out.device_ptr(),
                        n_u32 * bh,
                    )?;
                }
            }

            // 2. Mixer HyperConnection input + DFlash2 target taps capture.
            run_hyperconn_in(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].mixer_hc,
                &self.scratch,
                &self.config,
                n,
            )?;
            self.capture_dflash(layer_idx, n)?;

            // 3. Tree-aware GDN or QSA mixer (both strictly read-only on committed state).
            match (
                &self.config.layers[layer_idx].mixer,
                &self.weights.layers[layer_idx].mixer,
            ) {
                (
                    MixerSpec::GatedDeltaNet {
                        qk_heads,
                        v_heads,
                        head_dim,
                        conv_kernel,
                        sigmoid_gate,
                    },
                    MixerWeights::GatedDeltaNet(w),
                ) => {
                    let qkv_dim = (2 * qk_heads + v_heads) * head_dim;
                    let replay = ring.replay[layer_idx]
                        .as_ref()
                        .expect("GDN replay buffer allocated for tree verify");
                    let state = self.slots[slot].layers[layer_idx]
                        .as_ref()
                        .expect("GDN layer state");
                    let raw_qkv = replay.raw_qkv.device_ptr();
                    // SAFETY: tree buffers hold `MAX_TREE_NODES` rows and stay live until commit.
                    unsafe {
                        self.linear.forward_pair(
                            &self.stream,
                            &w.in_proj_qkv,
                            raw_qkv,
                            &w.in_proj_z,
                            self.scratch.z_raw.device_ptr(),
                            self.scratch.x_norm.device_ptr(),
                            n,
                        )?;
                        self.linear.forward(
                            &self.stream,
                            &w.in_proj_ab,
                            self.scratch.x_norm.device_ptr(),
                            self.scratch.ab_raw.device_ptr(),
                            n,
                        )?;
                        self.ops.gdn_conv_readonly_tree(
                            &self.stream,
                            GdnConvArgs {
                                qkv_in: raw_qkv,
                                conv_w: w.conv_w,
                                conv_tail: state.conv_tail.device_ptr(),
                                qkv_out: self.scratch.qkv_conv.device_ptr(),
                                tokens: n_u32,
                                qkv_dim,
                                conv_k: *conv_kernel,
                            },
                            conv_anc_ptr,
                        )?;
                        self.ops.gdn_verify_readonly128_tree(
                            &self.stream,
                            GdnRecurrenceArgs {
                                qkv_conv: self.scratch.qkv_conv.device_ptr(),
                                z_raw: self.scratch.z_raw.device_ptr(),
                                ab_raw: self.scratch.ab_raw.device_ptr(),
                                a_log: w.a_log,
                                dt_bias: w.dt_bias,
                                norm_w: w.norm,
                                rec_state: state.rec_state.device_ptr(),
                                out: self.scratch.gdn_out.device_ptr(),
                                tokens: n_u32,
                                qk_heads: *qk_heads,
                                v_heads: *v_heads,
                                head_dim: *head_dim,
                                eps: self.config.rms_norm_eps,
                                use_sigmoid_gate: *sigmoid_gate,
                            },
                            replay.updates.device_ptr(),
                            gdn_ckpts,
                            gdn_load_ptr,
                            gdn_save_ptr,
                        )?;
                        self.linear.forward(
                            &self.stream,
                            &w.out_proj,
                            self.scratch.gdn_out.device_ptr(),
                            self.scratch.mixer_out.device_ptr(),
                            n,
                        )?;
                    }
                }
                (
                    MixerSpec::SparseAttention {
                        q_heads,
                        kv_heads,
                        head_dim,
                        rope_dim,
                        indexer,
                    },
                    MixerWeights::SparseAttention(w),
                ) => {
                    let kv_layer = self.kv_pool.layer(layer_idx);
                    let tree_kv = ring.tree_qsa_kv[layer_idx]
                        .as_ref()
                        .expect("QSA tree KV buffer allocated for tree verify");
                    let k_scale_ptr = kv_layer.k_scales.as_ref().map(Region::device_ptr);
                    let v_scale_ptr = kv_layer.v_scales.as_ref().map(Region::device_ptr);
                    let ikn = w
                        .idx_k_norm
                        .expect("tree verify requires official QSA indexer");
                    let q_dst = if w.has_q_gate {
                        self.scratch.q_gate_raw.device_ptr()
                    } else {
                        self.scratch.q.device_ptr()
                    };
                    // SAFETY: tree_kv buffers hold `MAX_TREE_NODES` rows; paged KV is read-only here.
                    unsafe {
                        self.linear.forward_triple(
                            &self.stream,
                            &w.q_proj,
                            q_dst,
                            &w.k_proj,
                            tree_kv.k.device_ptr(),
                            &w.v_proj,
                            tree_kv.v.device_ptr(),
                            self.scratch.x_norm.device_ptr(),
                            n,
                        )?;
                        if w.has_q_gate {
                            self.ops.split_q_gate(
                                &self.stream,
                                self.scratch.q_gate_raw.device_ptr(),
                                self.scratch.q.device_ptr(),
                                self.scratch.q_gate.device_ptr(),
                                n_u32,
                                *q_heads,
                                *head_dim,
                            )?;
                        }
                        self.ops.head_rmsnorm_rope_tree(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: self.scratch.q.device_ptr(),
                                weight: w.q_norm,
                                pos_ptr,
                                tokens: n_u32,
                                start_pos: base_pos as u32,
                                heads: *q_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                            node_depths_ptr,
                        )?;
                        self.ops.head_rmsnorm_rope_tree(
                            &self.stream,
                            HeadNormRopeArgs {
                                x: tree_kv.k.device_ptr(),
                                weight: w.k_norm,
                                pos_ptr,
                                tokens: n_u32,
                                start_pos: base_pos as u32,
                                heads: *kv_heads,
                                head_dim: *head_dim,
                                rope_dim: *rope_dim,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                            node_depths_ptr,
                        )?;
                        self.linear.forward_pair(
                            &self.stream,
                            &w.index_q_proj,
                            self.scratch.idx_q.device_ptr(),
                            &w.index_k_proj,
                            tree_kv.idx_k.device_ptr(),
                            self.scratch.x_norm.device_ptr(),
                            n,
                        )?;
                        if let Some(iqn) = w.idx_q_norm {
                            self.ops.head_rmsnorm_rope_tree(
                                &self.stream,
                                HeadNormRopeArgs {
                                    x: self.scratch.idx_q.device_ptr(),
                                    weight: iqn,
                                    pos_ptr,
                                    tokens: n_u32,
                                    start_pos: base_pos as u32,
                                    heads: indexer.heads,
                                    head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                                node_depths_ptr,
                            )?;
                        }
                        if kv_layer.compressed_block_size > 0 {
                            self.ops.qsa_index_topk_compressed_tree(
                                &self.stream,
                                QsaIndexCompressedArgs {
                                    idx_q: self.scratch.idx_q.device_ptr(),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr,
                                    block_table,
                                    tokens: n_u32,
                                    start_pos: base_pos as u32,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: scores_stride.div_ceil(4).clamp(1, 512),
                                    topk_blocks: indexer.max_blocks,
                                },
                            )?;
                        } else {
                            self.ops.qsa_index_topk_official_tree(
                                &self.stream,
                                QsaIndexOfficialArgs {
                                    idx_q: self.scratch.idx_q.device_ptr(),
                                    idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                    idx_k_norm: ikn,
                                    block_scores: self.scratch.block_scores.device_ptr(),
                                    selected_blocks: self.scratch.sel_blocks.device_ptr(),
                                    selected_counts: self.scratch.sel_counts.device_ptr(),
                                    pos_ptr,
                                    block_table,
                                    tokens: n_u32,
                                    start_pos: base_pos as u32,
                                    idx_heads: indexer.heads,
                                    idx_head_dim: indexer.head_dim,
                                    rope_dim: (*rope_dim).min(indexer.head_dim),
                                    block_size: indexer.block_tokens,
                                    scores_stride,
                                    grid_blocks: scores_stride.clamp(1, 256),
                                    topk_blocks: indexer.max_blocks,
                                    eps: self.config.rms_norm_eps,
                                    rope_theta: self.config.rope_theta as f32,
                                },
                            )?;
                        }
                        let (k_p, v_p, ks_p, vs_p, sb_p, bt_p, stage_orig) = if let Some(stage) =
                            &self.scratch.qsa_kv_stage
                        {
                            let (kv_row, sc_row) =
                                kv_row_and_scale_bytes(*kv_heads, *head_dim, kv_layer.kv_precision);
                            let sel_stride = indexer.max_blocks + 1;
                            self.ops.qsa_stage_sparse_kv(
                                &self.stream,
                                QsaStageKvArgs {
                                    src_k: kv_layer.k_cache.device_ptr(),
                                    src_v: kv_layer.v_cache.device_ptr(),
                                    src_k_scales: k_scale_ptr,
                                    src_v_scales: v_scale_ptr,
                                    dst_k: stage.k.device_ptr(),
                                    dst_v: stage.v.device_ptr(),
                                    dst_k_scales: stage.k_scales.as_ref().map(Region::device_ptr),
                                    dst_v_scales: stage.v_scales.as_ref().map(Region::device_ptr),
                                    sel_blocks: self.scratch.sel_blocks.device_ptr(),
                                    sel_counts: self.scratch.sel_counts.device_ptr(),
                                    hash_key: stage.hash_key.device_ptr(),
                                    hash_val: stage.hash_val.device_ptr(),
                                    unique_blocks: stage.unique_blocks.device_ptr(),
                                    staged_sel_blocks: stage.sel_blocks.device_ptr(),
                                    stage_count: stage.stage_count.device_ptr(),
                                    pos_ptr,
                                    block_table,
                                    start_pos: base_pos as u32,
                                    rows: n_u32,
                                    sel_stride,
                                    hash_mask: stage.hash_mask,
                                    prefix_only: true,
                                    block_size: indexer.block_tokens,
                                    kv_row_bytes: kv_row,
                                    scale_row_bytes: sc_row,
                                    max_unique_blocks: (n_u32 * sel_stride)
                                        .min(stage.max_unique_blocks),
                                },
                            )?;
                            (
                                stage.k.device_ptr(),
                                stage.v.device_ptr(),
                                stage.k_scales.as_ref().map(Region::device_ptr),
                                stage.v_scales.as_ref().map(Region::device_ptr),
                                stage.sel_blocks.device_ptr(),
                                None,
                                Some(stage.unique_blocks.device_ptr()),
                            )
                        } else {
                            (
                                kv_layer.k_cache.device_ptr(),
                                kv_layer.v_cache.device_ptr(),
                                k_scale_ptr,
                                v_scale_ptr,
                                self.scratch.sel_blocks.device_ptr(),
                                block_table,
                                None,
                            )
                        };
                        self.ops.qsa_flash_decode_tree(
                            &self.stream,
                            QsaFlashDecodeArgs {
                                rows: n_u32,
                                selected_stride: indexer.max_blocks + 1,
                                q: self.scratch.q.device_ptr(),
                                k_cache: k_p,
                                v_cache: v_p,
                                k_scales: ks_p,
                                v_scales: vs_p,
                                selected_blocks: sb_p,
                                selected_counts: self.scratch.sel_counts.device_ptr(),
                                partial_m: self.scratch.qsa_split_m.device_ptr(),
                                partial_l: self.scratch.qsa_split_l.device_ptr(),
                                partial_o: self.scratch.qsa_split_o.device_ptr(),
                                out: self.scratch.attn_out.device_ptr(),
                                pos_ptr,
                                block_table: bt_p,
                                stage_orig_blocks: stage_orig,
                                start_pos: base_pos as u32,
                                q_heads: *q_heads,
                                kv_heads: *kv_heads,
                                head_dim: *head_dim,
                                block_size: indexer.block_tokens,
                                num_splits: QSA_DECODE_SPLITS as u32,
                                kv_mode,
                            },
                            tree_kv.k.device_ptr(),
                            tree_kv.v.device_ptr(),
                            ancestor_masks_ptr,
                        )?;
                        if w.has_q_gate {
                            self.ops.mul_sigmoid_inplace(
                                &self.stream,
                                self.scratch.attn_out.device_ptr(),
                                self.scratch.q_gate.device_ptr(),
                                n_u32 * *q_heads * *head_dim,
                            )?;
                        }
                        self.linear.forward(
                            &self.stream,
                            &w.o_proj,
                            self.scratch.attn_out.device_ptr(),
                            self.scratch.mixer_out.device_ptr(),
                            n,
                        )?;
                    }
                }
                _ => unreachable!("mixer weights match layer spec"),
            }

            if let Some(LayerPleWeights::LegacyProj(ple_proj)) = &self.weights.layers[layer_idx].ple
            {
                // SAFETY: `ple_gathered` holds `n` rows and `mixer_out` holds `[n, h]`.
                unsafe {
                    self.linear.forward(
                        &self.stream,
                        ple_proj,
                        self.scratch.ple_gathered.device_ptr(),
                        self.scratch.ple_delta.device_ptr(),
                        n,
                    )?;
                    self.ops.add_inplace(
                        &self.stream,
                        self.scratch.mixer_out.device_ptr(),
                        self.scratch.ple_delta.device_ptr(),
                        (n * h as usize) as u32,
                    )?;
                }
            }

            run_hyperconn_out(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].mixer_hc,
                self.scratch.mixer_out.device_ptr(),
                &self.scratch,
                &self.config,
                n,
            )?;
            run_hyperconn_in(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                &self.scratch,
                &self.config,
                n,
            )?;

            let FfnSpec::Moe {
                routed_experts,
                active_experts,
                expert_intermediate,
                shared_intermediate,
            } = self.config.layers[layer_idx].ffn;
            run_moe_ffn(
                &self.ops,
                &self.linear,
                &self.stream,
                layer_idx,
                &self.weights.layers[layer_idx].moe,
                self.expert_cache.as_ref(),
                &self.scratch,
                n,
                h,
                routed_experts,
                active_experts,
                expert_intermediate,
                shared_intermediate,
                true,
                self.routing_policy,
            )?;

            run_hyperconn_out(
                &self.ops,
                &self.linear,
                &self.stream,
                &self.weights.layers[layer_idx].ffn_hc,
                self.scratch.ffn_out.device_ptr(),
                &self.scratch,
                &self.config,
                n,
            )?;
        }

        run_final_norm(
            &self.ops,
            &self.linear,
            &self.stream,
            &self.weights.final_norm,
            &self.scratch,
            &self.config,
            n,
        )?;

        let vocab = self.config.vocab_size;
        // SAFETY: `final_norm` and `logits` hold `n <= MAX_TREE_NODES` rows.
        unsafe {
            if self.weights.lm_head.format == WeightFormat::Bf16 && n > 1 && h % 8 == 0 {
                self.ops.lm_head_verify(
                    &self.stream,
                    self.weights.lm_head.data,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n_u32,
                    vocab,
                    h,
                )?;
            } else {
                self.linear.forward(
                    &self.stream,
                    &self.weights.lm_head,
                    self.scratch.final_norm.device_ptr(),
                    self.scratch.logits.device_ptr(),
                    n,
                )?;
            }
            let tiles = (self.scratch.lm_argmax_val.bytes() / 4 / n)
                .min(LM_ARGMAX_BLOCKS)
                .min(vocab.div_ceil(256) as usize)
                .max(1);
            self.ops.logits_argmax_rows(
                &self.stream,
                self.scratch.logits.device_ptr(),
                self.scratch.lm_argmax_val.device_ptr(),
                self.scratch.lm_argmax_idx.device_ptr(),
                self.scratch.sampled_token.device_ptr(),
                n_u32,
                vocab,
                tiles as u32,
            )?;
        }
        Ok(())
    }

    fn commit_tree_path(
        &mut self,
        slot: usize,
        base_pos: usize,
        accepted_nodes: &[usize],
        committed_tokens: &[u32],
    ) -> Result<()> {
        let path = TreeAcceptedPath::from_nodes(accepted_nodes);
        self.slots[slot]
            .token_history
            .extend_from_slice(committed_tokens);

        let kv_mode = match self.kv_precision {
            KvPrecision::Bf16 => 0u32,
            KvPrecision::Fp8 => 1u32,
            KvPrecision::Nvfp4 => 2u32,
        };
        let block_table = Some(self.slots[slot].kv_block_table.device_ptr());
        let bh = self.config.hyper_branches * self.config.hidden_size;

        if let Some(ring) = &self.spec_ring {
            // 1. Commit accepted path into all GDN recurrent states + conv tails.
            let gdn_layers: Vec<GdnCommitLayer> = ring
                .replay
                .iter()
                .zip(&self.slots[slot].layers)
                .filter_map(|(replay, state)| {
                    let replay = replay.as_ref()?;
                    let state = state.as_ref().expect("GDN layer state");
                    Some(GdnCommitLayer {
                        state: state.rec_state.device_ptr().0,
                        tail: state.conv_tail.device_ptr().0,
                        updates: replay.updates.device_ptr().0,
                        raw: replay.raw_qkv.device_ptr().0,
                        heads: replay.heads,
                        channels: replay.channels,
                        kernel: replay.conv_kernel,
                        reserved: 0,
                    })
                })
                .collect();
            if !gdn_layers.is_empty() {
                // SAFETY: each GDN layer state is disjoint and `replay` holds the tree's updates.
                unsafe {
                    self.ops
                        .gdn_commit_layers_tree(&self.stream, &gdn_layers, path)?;
                }
            }

            // 2. Append ONLY accepted path K/V/idx_k rows into the paged QSA KV pool.
            for (layer_idx, tree_kv) in ring.tree_qsa_kv.iter().enumerate() {
                let Some(tree_kv) = tree_kv else {
                    continue;
                };
                let kv_layer = self.kv_pool.layer(layer_idx);
                let qsa_tail = self.slots[slot].qsa_idx_tails[layer_idx]
                    .as_ref()
                    .map(Region::device_ptr);
                let use_compressed = kv_layer.compressed_block_size > 0 && qsa_tail.is_some();
                let append_idx_dim = if use_compressed { 0 } else { tree_kv.idx_dim };
                // SAFETY: `tree_kv` holds the tree's rotated K, V, and idx_k rows on `self.stream`.
                unsafe {
                    if kv_mode == 0 {
                        self.ops.kv_cache_append_tree(
                            &self.stream,
                            KvAppendArgs {
                                k_in: tree_kv.k.device_ptr(),
                                v_in: tree_kv.v.device_ptr(),
                                idx_k_in: tree_kv.idx_k.device_ptr(),
                                k_cache: kv_layer.k_cache.device_ptr(),
                                v_cache: kv_layer.v_cache.device_ptr(),
                                idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                pos_ptr: None,
                                block_table,
                                tokens: path.len,
                                start_pos: base_pos as u32,
                                kv_dim: tree_kv.kv_heads * tree_kv.head_dim,
                                idx_dim: append_idx_dim,
                            },
                            path,
                        )?;
                    } else {
                        self.ops.kv_cache_append_quant_tree(
                            &self.stream,
                            KvAppendQuantArgs {
                                k_in: tree_kv.k.device_ptr(),
                                v_in: tree_kv.v.device_ptr(),
                                idx_k_in: tree_kv.idx_k.device_ptr(),
                                k_cache: kv_layer.k_cache.device_ptr(),
                                v_cache: kv_layer.v_cache.device_ptr(),
                                k_scales: kv_layer
                                    .k_scales
                                    .as_ref()
                                    .expect("quantized KV scales")
                                    .device_ptr(),
                                v_scales: kv_layer
                                    .v_scales
                                    .as_ref()
                                    .expect("quantized KV scales")
                                    .device_ptr(),
                                idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                pos_ptr: None,
                                block_table,
                                tokens: path.len,
                                start_pos: base_pos as u32,
                                kv_heads: tree_kv.kv_heads,
                                head_dim: tree_kv.head_dim,
                                idx_dim: append_idx_dim,
                                kv_mode,
                            },
                            path,
                        )?;
                    }
                    if use_compressed
                        && let (
                            MixerSpec::SparseAttention {
                                rope_dim, indexer, ..
                            },
                            MixerWeights::SparseAttention(w),
                        ) = (
                            &self.config.layers[layer_idx].mixer,
                            &self.weights.layers[layer_idx].mixer,
                        )
                        && let Some(ikn) = w.idx_k_norm
                    {
                        self.ops.qsa_compress_idx_k_tree(
                            &self.stream,
                            QsaCompressIdxArgs {
                                idx_k_in: tree_kv.idx_k.device_ptr(),
                                idx_k_tail: qsa_tail.expect("checked above"),
                                idx_k_norm: ikn,
                                idx_k_cache: kv_layer.idx_k_cache.device_ptr(),
                                pos_ptr: None,
                                block_table,
                                tokens: path.len,
                                start_pos: base_pos as u32,
                                idx_dim: tree_kv.idx_dim,
                                rope_dim: (*rope_dim).min(indexer.head_dim),
                                block_size: indexer.block_tokens,
                                eps: self.config.rms_norm_eps,
                                rope_theta: self.config.rope_theta as f32,
                            },
                            path,
                        )?;
                    }
                }
            }

            // 3. Commit accepted path into the official PLE dilated conv tail.
            if let Some(ple_in) = &ring.tree_ple_in
                && let Some(tail) = &self.slots[slot].ple_conv_tail
                && let Some((conv_kernel, dilation)) =
                    self.weights.layers.iter().find_map(|l| match l.ple {
                        Some(LayerPleWeights::Official {
                            conv_kernel,
                            dilation,
                            ..
                        }) => Some((conv_kernel, dilation)),
                        _ => None,
                    })
            {
                let state_len = conv_kernel.saturating_sub(1) * dilation;
                // SAFETY: `tree_ple_in` holds the tree's pre-conv rows and `tail` holds `[state_len, bh]`.
                unsafe {
                    self.ops.dilated_conv1d_commit_tree(
                        &self.stream,
                        ple_in.device_ptr(),
                        tail.device_ptr(),
                        path,
                        bh,
                        state_len,
                    )?;
                }
            }
        }

        // 4. Gather and commit accepted target hidden taps into DFlash2 context KV.
        self.commit_dflash_tree(slot, base_pos, path)?;
        Ok(())
    }
}

/// Fills `out` with up to `max_len` chronological tokens ending at `tree.tokens[node]`
/// by walking up `tree.parents` and then pulling from committed `prefix`.
fn fill_branch_suffix(
    prefix: &[u32],
    tree: &DraftTree,
    node: usize,
    max_len: usize,
    out: &mut Vec<u32>,
) {
    out.clear();
    let mut cur = node as i32;
    while cur >= 0 && out.len() < max_len {
        let u = cur as usize;
        out.push(tree.tokens[u]);
        cur = tree.parents[u];
    }
    let rem = max_len.saturating_sub(out.len());
    if rem > 0 && !prefix.is_empty() {
        let take = rem.min(prefix.len());
        let start = prefix.len() - take;
        for &tok in prefix[start..].iter().rev() {
            out.push(tok);
        }
    }
    out.reverse();
}
