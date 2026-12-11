pub use ion_kernels::ops::{MAX_TREE_CHECKPOINTS, MAX_TREE_NODES, TreeVerifyMeta};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AcceptancePolicy {
    #[default]
    Exact,
    TypicalRatio {
        ratio: f32,
    },
}

#[derive(Clone, Debug)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u32>,
    pub ancestor_masks: Vec<u32>,
    pub children: Vec<Vec<usize>>,
}

impl DraftTree {
    pub fn from_raw_nodes(raw_tokens: &[u32], raw_parents: &[i32]) -> Option<Self> {
        let n = raw_tokens.len();
        if n == 0 || n > MAX_TREE_NODES || raw_parents.len() != n || raw_parents[0] != -1 {
            return None;
        }
        let mut raw_children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, &p) in raw_parents.iter().enumerate().skip(1) {
            if p < 0 || (p as usize) >= i {
                return None;
            }
            raw_children[p as usize].push(i);
        }

        let mut tokens = Vec::with_capacity(n);
        let mut parents = Vec::with_capacity(n);
        let mut depths = Vec::with_capacity(n);
        let mut ancestor_masks = Vec::with_capacity(n);
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];

        let mut stack: Vec<(usize, i32, u32, u32)> = Vec::with_capacity(n);
        stack.push((0, -1, 0, 0));
        while let Some((raw_idx, new_parent, depth, parent_mask)) = stack.pop() {
            let new_idx = tokens.len();
            tokens.push(raw_tokens[raw_idx]);
            parents.push(new_parent);
            depths.push(depth);
            let mask = parent_mask | (1u32 << new_idx);
            ancestor_masks.push(mask);
            if new_parent >= 0 {
                children[new_parent as usize].push(new_idx);
            }
            for &child in raw_children[raw_idx].iter().rev() {
                stack.push((child, new_idx as i32, depth + 1, mask));
            }
        }

        Some(Self {
            tokens,
            parents,
            depths,
            ancestor_masks,
            children,
        })
    }

    pub fn from_dfs_nodes(dfs_tokens: &[u32], dfs_parents: &[i32]) -> Option<Self> {
        let n = dfs_tokens.len();
        if n == 0 || n > MAX_TREE_NODES || dfs_parents.len() != n || dfs_parents[0] != -1 {
            return None;
        }
        let mut depths = vec![0u32; n];
        let mut ancestor_masks = vec![0u32; n];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        ancestor_masks[0] = 1u32;
        for i in 1..n {
            let p = dfs_parents[i];
            if p < 0 || (p as usize) >= i {
                return None;
            }
            let pu = p as usize;
            depths[i] = depths[pu] + 1;
            ancestor_masks[i] = ancestor_masks[pu] | (1u32 << i);
            children[pu].push(i);
        }
        Some(Self {
            tokens: dfs_tokens.to_vec(),
            parents: dfs_parents.to_vec(),
            depths,
            ancestor_masks,
            children,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn drafted_count(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    pub fn merge_branch(&self, branch: &[u32]) -> Self {
        let mut cur = 0usize;
        let mut matched = 0usize;
        for &tok in branch.iter().take(7) {
            let Some(child) = self.children[cur]
                .iter()
                .copied()
                .find(|&c| self.tokens[c] == tok)
            else {
                break;
            };
            cur = child;
            matched += 1;
        }
        let max_add = 7usize.saturating_sub(self.depths[cur] as usize);
        let rem = &branch[matched..branch.len().min(matched + max_add)];
        if rem.is_empty() {
            return self.clone();
        }
        let budget = MAX_TREE_NODES.saturating_sub(rem.len());
        let n = self.tokens.len();
        let anc_mask = self.ancestor_masks[cur];
        let mut keep = vec![false; n];
        let mut kept = 0usize;
        for (i, flag) in keep.iter_mut().enumerate() {
            if (anc_mask & (1u32 << i)) != 0 {
                *flag = true;
                kept += 1;
            }
        }
        for depth in 1u32..=7 {
            if kept >= budget {
                break;
            }
            for i in 0..n {
                if kept >= budget {
                    break;
                }
                if !keep[i]
                    && self.depths[i] == depth
                    && (self.parents[i] < 0 || keep[self.parents[i] as usize])
                {
                    keep[i] = true;
                    kept += 1;
                }
            }
        }
        let mut remap = vec![usize::MAX; n];
        let mut raw_tokens = Vec::with_capacity(kept + rem.len());
        let mut raw_parents = Vec::with_capacity(kept + rem.len());
        for i in 0..n {
            if keep[i] {
                remap[i] = raw_tokens.len();
                raw_tokens.push(self.tokens[i]);
                let p = if self.parents[i] < 0 {
                    -1
                } else {
                    remap[self.parents[i] as usize] as i32
                };
                raw_parents.push(p);
            }
        }
        let mut parent = remap[cur] as i32;
        for &tok in rem {
            let idx = raw_tokens.len() as i32;
            raw_tokens.push(tok);
            raw_parents.push(parent);
            parent = idx;
        }
        Self::from_raw_nodes(&raw_tokens, &raw_parents).unwrap_or_else(|| self.clone())
    }

    pub fn accept_path_with_policy(
        &self,
        target_tokens: &[u32],
        edge_logits: Option<&[f32]>,
        policy: AcceptancePolicy,
        temperature: f32,
    ) -> (Vec<usize>, Vec<u32>) {
        let mut accepted_nodes = Vec::with_capacity(8);
        let mut emitted = Vec::with_capacity(8);
        let mut cur = 0usize;
        accepted_nodes.push(0);
        let eff_temp = if temperature > 0.0 && temperature.is_finite() {
            temperature
        } else {
            1.0
        };
        while let Some(&tok) = target_tokens.get(cur) {
            if let Some(child) = self.children[cur]
                .iter()
                .copied()
                .find(|&c| self.tokens[c] == tok)
            {
                emitted.push(tok);
                accepted_nodes.push(child);
                cur = child;
                continue;
            }
            if let (AcceptancePolicy::TypicalRatio { ratio }, Some(logits)) = (policy, edge_logits)
                && ratio > 0.0
                && ratio <= 1.0
                && !self.children[cur].is_empty()
            {
                let target_logit = logits[cur];
                let best_child = self.children[cur]
                    .iter()
                    .copied()
                    .max_by(|&a, &b| logits[16 + a].total_cmp(&logits[16 + b]));
                if let Some(child) = best_child {
                    let child_logit = logits[16 + child];
                    let delta = (child_logit - target_logit) / eff_temp;
                    if delta.is_finite() && delta.exp() >= ratio {
                        emitted.push(self.tokens[child]);
                        accepted_nodes.push(child);
                        cur = child;
                        continue;
                    }
                }
            }
            emitted.push(tok);
            break;
        }
        (accepted_nodes, emitted)
    }

    pub fn accept_path(&self, target_tokens: &[u32]) -> (Vec<usize>, Vec<u32>) {
        self.accept_path_with_policy(target_tokens, None, AcceptancePolicy::Exact, 1.0)
    }

    pub fn build_gpu_meta(&self, conv_k: u32, ple_k: u32, ple_dilation: u32) -> TreeVerifyMeta {
        let n = self.tokens.len();
        let mut meta = TreeVerifyMeta::default();
        for i in 0..MAX_TREE_NODES {
            meta.gdn_parent[i] = -1;
            meta.gdn_save_slot[i] = -1;
            meta.gdn_load_slot[i] = -1;
            meta.conv_anc[i] = [-1; 3];
            meta.ple_anc[i] = [-1; 4];
        }

        for i in 0..n {
            meta.node_depths[i] = self.depths[i];
            meta.ancestor_masks[i] = self.ancestor_masks[i];
            meta.gdn_parent[i] = self.parents[i];
        }

        let mut free_slots: Vec<i32> = (0..MAX_TREE_CHECKPOINTS as i32).rev().collect();
        let mut node_slot: [i32; MAX_TREE_NODES] = [-1; MAX_TREE_NODES];
        let mut remaining_children: [usize; MAX_TREE_NODES] = [0; MAX_TREE_NODES];
        for (rem, ch) in remaining_children.iter_mut().zip(&self.children).take(n) {
            *rem = ch.len();
        }
        let mut prev_node: i32 = -1;
        for i in 0..n {
            let p = self.parents[i];
            if p >= 0 {
                let pu = p as usize;
                if p != prev_node {
                    let slot = node_slot[pu];
                    debug_assert!(slot >= 0, "branch parent must have saved a checkpoint slot");
                    meta.gdn_load_slot[i] = slot;
                }
                remaining_children[pu] = remaining_children[pu].saturating_sub(1);
                if remaining_children[pu] == 0 && node_slot[pu] >= 0 {
                    free_slots.push(node_slot[pu]);
                    node_slot[pu] = -1;
                }
            }
            if self.children[i].len() >= 2 {
                let slot = free_slots
                    .pop()
                    .expect("16-node tree needs at most 7 simultaneous checkpoints");
                node_slot[i] = slot;
                meta.gdn_save_slot[i] = slot;
            }
            prev_node = i as i32;
        }

        let gdn_hist = conv_k.saturating_sub(1).min(3) as usize;
        for i in 0..n {
            for j in 0..gdn_hist {
                let lag = gdn_hist - j;
                meta.conv_anc[i][j] = self.walk_back(i, lag);
            }
        }

        let taps = (ple_k as usize).min(4);
        for i in 0..n {
            for k in 0..taps {
                let lag = (taps - 1 - k) * ple_dilation.max(1) as usize;
                meta.ple_anc[i][k] = self.walk_back(i, lag);
            }
        }

        meta
    }

    fn walk_back(&self, node: usize, lag: usize) -> i32 {
        let mut cur = node as i32;
        for step in 0..lag {
            let p = self.parents[cur as usize];
            if p < 0 {
                let remaining = lag - step;
                return -(remaining as i32);
            }
            cur = p;
        }
        cur
    }
}
